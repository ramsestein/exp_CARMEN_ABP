"""Etapa 03 — Fase A: continuación autosupervisada de CARMEN con LoRA sobre ABP de MIMIC-III WDB.

Sin etiquetas. Pérdidas (en el espacio normalizado de parches de CARMEN):
  masked:    MSE de reconstrucción en el 30 % de parches enmascarados (atención bidireccional)
  next_pred: MSE de los K parches futuros desde cada posición (atención causal)
Salida: lora_state.pt + curva de pérdidas. Checkpoint cada `ckpt_every_min`.
"""
from __future__ import annotations

import time

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.model import abp_batch, load_wrapper
from common.store import local, pull, push, run_stage
from common.windows import RandomWindows

STAGE = "s03_pretrain"
WIN_S = 60


def next_pred_loss(out: dict) -> torch.Tensor:
    pred, patches, mask = out["next_pred"], out["patches"], out["patch_mask"]   # (B,N,K,P), (B,N,P), (B,N)
    K = pred.shape[2]
    losses = []
    for k in range(1, K + 1):
        tgt = patches[:, k:]
        valid = mask[:, k:] & mask[:, :-k]
        if valid.any():
            losses.append(F.mse_loss(pred[:, :-k, k - 1][valid], tgt[valid]))
    return torch.stack(losses).mean()


def masked_loss(model, batch, ratio: float = 0.3) -> torch.Tensor:
    with torch.no_grad():
        probe = model(batch, task="masked")
    m = probe["patch_mask"] & (torch.rand_like(probe["patch_mask"].float()) < ratio)
    out = model(batch, task="masked", extra_content_mask=m)
    return F.mse_loss(out["reconstructed"][m], out["patches"][m])


def main(cfg: dict) -> None:
    pre = pull(cfg, "s02_preprocess")
    pull(cfg, STAGE)                       # checkpoint parcial, si una instancia anterior cayó
    idx = pd.read_parquet(pre / "index.parquet", columns=["db", "rec", "split"])
    tr = idx[(idx.db == "mimic3wdb") & (idx.split == "train")]
    va = idx[(idx.db == "mimic3wdb") & (idx.split == "val")]
    t = cfg["train"]["pretrain"]

    wrapper = load_wrapper(cfg)
    lc = cfg["lora"]
    n = wrapper.inject_lora(rank=lc["r"], alpha=lc["alpha"], dropout_p=lc["dropout"],
                            target_modules=tuple(lc["target_modules"]))
    print(f"parámetros LoRA entrenables: {n:,}")
    model, P = wrapper.model, wrapper.patch_size
    opt = torch.optim.AdamW(wrapper.lora_parameters(), lr=t["lr"], weight_decay=0.01)

    ckpt = local(STAGE, "lora_state.pt")
    step0, best, bad = 0, float("inf"), 0
    if ckpt.exists():                      # reanudación tras interrupción de la instancia
        st = torch.load(ckpt, map_location="cuda")
        model.load_state_dict(st["lora"], strict=False)
        opt.load_state_dict(st["opt"])
        step0, best = st["step"], st["best"]

    dl = DataLoader(RandomWindows(tr, pre / "signals", WIN_S, t["max_steps"] * t["batch_size"], cfg["seed"]),
                    batch_size=t["batch_size"], num_workers=8)
    dv = DataLoader(RandomWindows(va, pre / "signals", WIN_S, 50 * t["batch_size"], cfg["seed"] + 1),
                    batch_size=t["batch_size"], num_workers=8)
    log, last_ck = [], time.time()
    model.train()
    for step, x in enumerate(dl, start=step0):
        if step >= t["max_steps"]:
            break
        batch = abp_batch(x.cuda(), P)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = masked_loss(model, batch) + next_pred_loss(model(batch, task="next_pred"))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapper.lora_parameters(), 1.0)
        opt.step()

        if step % t["eval_every"] == 0:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                vl = sum(float(masked_loss(model, abp_batch(v.cuda(), P))
                               + next_pred_loss(model(abp_batch(v.cuda(), P), task="next_pred")))
                         for v in dv) / len(dv)
            model.train()
            log.append({"step": step, "train": float(loss), "val": vl})
            print(log[-1])
            if vl < best - 1e-4:
                best, bad = vl, 0
                torch.save({k: v for k, v in model.state_dict().items() if "lora" in k},
                           local(STAGE, "lora_best.pt"))
            else:
                bad += 1
                if bad >= t["patience_evals"]:
                    break
        if time.time() - last_ck > t["ckpt_every_min"] * 60:
            torch.save({"lora": {k: v for k, v in model.state_dict().items() if "lora" in k},
                        "opt": opt.state_dict(), "step": step, "best": best}, ckpt)
            pd.DataFrame(log).to_csv(local(STAGE, "loss.csv"), index=False)
            push(cfg, STAGE)                # el checkpoint sobrevive si Vast corta la instancia
            last_ck = time.time()
    pd.DataFrame(log).to_csv(local(STAGE, "loss.csv"), index=False)


if __name__ == "__main__":
    run_stage(STAGE, main)
