"""Etapa 04 — Fases B y C: cabezas categóricas (normalidad y pre-evento) + escalado de temperatura.

Entrada causal: últimos `score_context_s` s (solo pasado). Objetivo: los 6 s siguientes a 25 Hz.
Backbone CARMEN + LoRA de la fase A congelados; solo se entrena la cabeza.
Salida: head_stable.pt, head_pre.pt, calibration.json (G2: PIT, ECE).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.model import ProbHead, abp_batch, last_position, load_wrapper, quantize_target, split_context_target
from common.store import local, pull, run_stage
from common.windows import EndingWindows

STAGE = "s04_heads"


def load_backbone(cfg: dict):
    w = load_wrapper(cfg)
    lc = cfg["lora"]
    w.inject_lora(rank=lc["r"], alpha=lc["alpha"], dropout_p=0.0, target_modules=tuple(lc["target_modules"]))
    lora_file = local("s03_pretrain", "lora_best.pt")
    if lora_file.exists():                                   # ablación "sin fase A": no existe el fichero
        w.model.load_state_dict(torch.load(lora_file, map_location="cuda"), strict=False)
    w.model.eval()
    for p in w.model.parameters():
        p.requires_grad_(False)
    return w


def encode(w, x: torch.Tensor, cfg: dict):
    s = cfg["signal"]
    ctx, tgt, mu, sd = split_context_target(x, s["score_context_s"], s["block_s"], s["head_fs"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        b = abp_batch(ctx, w.patch_size)
        h = last_position(w.model(b, task="next_pred"), b).float()
    stats = torch.stack([mu, sd], -1) / 100.0
    return h, stats, tgt, mu, sd


def train_head(w, ds_tr, ds_va, cfg: dict, name: str) -> ProbHead:
    hc, s = cfg["train"]["head"], cfg["signal"]
    head = ProbHead(w.d_model, n_out=s["block_s"] * s["head_fs"], n_bins=hc["n_bins"]).cuda()
    opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr=hc["lr"])
    dl = DataLoader(ds_tr, batch_size=hc["batch_size"], shuffle=True, num_workers=8, drop_last=True)
    best, bad, step = float("inf"), 0, 0
    while step < hc["max_steps"]:
        for x in dl:
            h, st, tgt, mu, sd = encode(w, x.cuda(), cfg)
            y = quantize_target(tgt, mu, sd, hc["n_bins"], hc["clip_sd"])
            loss = F.cross_entropy(head(h, st).flatten(0, 1), y.flatten())
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if step % 500 == 0:
                vl = eval_nll(w, head, ds_va, cfg)
                print(name, step, float(loss), vl)
                if vl < best - 1e-4:
                    best, bad = vl, 0
                    torch.save(head.state_dict(), local(STAGE, f"head_{name}.pt"))
                else:
                    bad += 1
                if bad >= hc["patience_evals"] or step >= hc["max_steps"]:
                    head.load_state_dict(torch.load(local(STAGE, f"head_{name}.pt")))
                    return head
    head.load_state_dict(torch.load(local(STAGE, f"head_{name}.pt")))
    return head


@torch.no_grad()
def eval_nll(w, head, ds, cfg, max_batches: int = 50) -> float:
    hc = cfg["train"]["head"]
    tot, n = 0.0, 0
    for i, x in enumerate(DataLoader(ds, batch_size=hc["batch_size"], num_workers=8)):
        if i >= max_batches:
            break
        h, st, tgt, mu, sd = encode(w, x.cuda(), cfg)
        y = quantize_target(tgt, mu, sd, hc["n_bins"], hc["clip_sd"])
        tot += float(F.cross_entropy(head(h, st).flatten(0, 1), y.flatten(), reduction="sum"))
        n += y.numel()
    return tot / max(n, 1)


@torch.no_grad()
def temperature_and_calibration(w, head, ds_va, cfg) -> dict:
    """Ajusta la temperatura en validación y calcula PIT (uniformidad) y ECE del bin más probable."""
    hc = cfg["train"]["head"]
    L, Y = [], []
    for i, x in enumerate(DataLoader(ds_va, batch_size=hc["batch_size"], num_workers=8)):
        if i >= 40:
            break
        h, st, tgt, mu, sd = encode(w, x.cuda(), cfg)
        L.append((head(h, st) * head.log_temp.exp()).cpu())      # logits sin temperatura
        Y.append(quantize_target(tgt, mu, sd, hc["n_bins"], hc["clip_sd"]).cpu())
    L, Y = torch.cat(L).flatten(0, 1), torch.cat(Y).flatten()
    temps = torch.linspace(0.5, 3.0, 26)
    nll = [float(F.cross_entropy(L / t, Y)) for t in temps]
    T = float(temps[int(np.argmin(nll))])
    head.log_temp.data = torch.tensor(np.log(T)).to(head.log_temp.device)
    P = F.softmax(L / T, -1)
    cdf = P.cumsum(-1)
    pit = (cdf.gather(-1, Y[:, None]).squeeze() - 0.5 * P.gather(-1, Y[:, None]).squeeze()).numpy()
    hist, _ = np.histogram(pit, bins=10, range=(0, 1))
    conf, pred = P.max(-1)
    acc = (pred == Y).float()
    bins = torch.linspace(0, 1, 11)
    ece = sum(float((acc[(conf > a) & (conf <= b)].mean() - conf[(conf > a) & (conf <= b)].mean()).abs())
              * float(((conf > a) & (conf <= b)).float().mean())
              for a, b in zip(bins[:-1], bins[1:]) if ((conf > a) & (conf <= b)).any())
    return {"temperature": T, "nll_val": min(nll), "pit_hist": hist.tolist(),
            "pit_max_dev": float(np.abs(hist / hist.sum() - 0.1).max()), "ece": ece}


def main(cfg: dict) -> None:
    pre = pull(cfg, "s02_preprocess")
    pull(cfg, "s03_pretrain")
    idx = pd.read_parquet(pre / "index.parquet")
    T = cfg["events"]["primary_threshold"]
    idx = idx[(idx["T"] == T) & idx.db.isin(["vitaldb", "mimic3wdb"])]
    L = cfg["signal"]["score_context_s"] + cfg["signal"]["block_s"]
    root = pre / "signals"
    w = load_backbone(cfg)
    report = {}
    for name, wt in [("stable", "stable"), ("pre", "pre_event")]:
        tr = EndingWindows(idx[(idx.split == "train") & (idx.win_type == wt)], root, L)
        va = EndingWindows(idx[(idx.split == "val") & (idx.win_type == wt)], root, L)
        print(name, "ventanas train/val:", len(tr), len(va))
        head = train_head(w, tr, va, cfg, name)
        report[name] = temperature_and_calibration(w, head, va, cfg)
        torch.save(head.state_dict(), local(STAGE, f"head_{name}.pt"))
    json.dump(report, open(local(STAGE, "calibration.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_stage(STAGE, main)
