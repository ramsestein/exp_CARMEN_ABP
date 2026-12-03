"""Etapa 06 — comparadores C1 y C2, en los mismos registros e instantes que la etapa 05.

C1: NLL de Chronos-T5 (zero-shot) del siguiente bloque a 25 Hz con su propio tokenizador.
    Chronos predice 64 pasos por llamada (~2,6 s a 25 Hz); se puntúan los 64 primeros
    pasos de cada bloque de 6 s.
C2: MSE de la predicción puntual del siguiente bloque de CARMEN ORIGINAL (sin LoRA ni cabeza),
    en unidades normalizadas por la DE del contexto.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common.model import abp_batch, load_wrapper
from common.store import local, pull, run_stage
from common.windows import clean, signal

STAGE = "s06_comparators"


@torch.no_grad()
def chronos_blocks(x: np.ndarray, pipe, cfg: dict, batch: int = 128) -> pd.DataFrame:
    s, fs_c = cfg["signal"], cfg["chronos"]["fs"]
    step, L = 100 // fs_c, (s["score_context_s"] + s["block_s"]) * 100
    ends = [e for e in np.arange(L, len(x) + 1, s["block_s"] * 100) if clean(x[e - L:e])]
    tok, t5 = pipe.tokenizer, pipe.model.model
    H = pipe.model.config.prediction_length
    rows = []
    for i in range(0, len(ends), batch):
        es = ends[i:i + batch]
        w = np.stack([np.asarray(x[e - L:e], dtype=np.float32).reshape(-1, step).mean(1) for e in es])
        nc = s["score_context_s"] * fs_c
        ctx, tgt = torch.from_numpy(w[:, :nc]), torch.from_numpy(w[:, nc:nc + H])
        ids, mask, scale = tok.context_input_transform(ctx)
        lab, lab_mask = tok.label_input_transform(tgt, scale)
        out = t5(input_ids=ids.to(t5.device), attention_mask=mask.to(t5.device), labels=lab.to(t5.device))
        nll = F.cross_entropy(out.logits.float().transpose(1, 2), lab.to(t5.device), reduction="none").mean(1)
        rows += [{"b_end_s": e / 100, "nll_chronos": float(v)} for e, v in zip(es, nll)]
    return pd.DataFrame(rows)


@torch.no_grad()
def carmen_mse_blocks(x: np.ndarray, w, cfg: dict, batch: int = 256) -> pd.DataFrame:
    s = cfg["signal"]
    L, nc = (s["score_context_s"] + s["block_s"]) * 100, s["score_context_s"] * 100
    ends = [e for e in np.arange(L, len(x) + 1, s["block_s"] * 100) if clean(x[e - L:e])]
    rows = []
    for i in range(0, len(ends), batch):
        es = ends[i:i + batch]
        xb = torch.from_numpy(np.stack([np.asarray(x[e - L:e], dtype=np.float32) for e in es])).cuda()
        ctx, tgt = xb[:, :nc], xb[:, nc:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            b = abp_batch(ctx, w.patch_size)
            out = w.model(b, task="next_pred")
        enc_idx = out["patch_mask"].long().sum(1) - 1
        pred = out["next_pred"][torch.arange(len(es)), enc_idx].float()          # (B, K, P) normalizado
        K, P = pred.shape[1], pred.shape[2]
        loc, scale = ctx.mean(1, keepdim=True), ctx.std(1, keepdim=True).clamp(min=1.0)
        truth = ((tgt[:, :K * P] - loc) / scale).view(len(es), K, P)
        # VERIFICAR: si el escalador interno de CARMEN no es media/DE de la ventana,
        # sustituir loc/scale por out["loc"], out["scale"].
        mse = ((pred - truth) ** 2).mean((1, 2))
        rows += [{"b_end_s": e / 100, "mse_carmen": float(v)} for e, v in zip(es, mse)]
    return pd.DataFrame(rows)


def agg_simple(blocks: pd.DataFrame, inst: pd.DataFrame, col: str, cfg: dict) -> pd.Series:
    W, b = cfg["signal"]["context_s"], blocks.sort_values("b_end_s")
    t_b = b.b_end_s.to_numpy()
    vals = []
    for t in inst.t_s.to_numpy():
        g = b[col].to_numpy()[np.searchsorted(t_b, t - W, "right"):np.searchsorted(t_b, t, "right")]
        vals.append(g.mean() if len(g) >= 0.5 * W / cfg["signal"]["block_s"] else np.nan)
    return pd.Series(vals, index=inst.index)


def main(cfg: dict) -> None:
    from chronos import ChronosPipeline
    pre = pull(cfg, "s02_preprocess")
    f5 = pull(cfg, "s05_features")
    feats = pd.read_parquet(f5 / "features.parquet")
    pipe = ChronosPipeline.from_pretrained(cfg["chronos"]["model"], device_map="cuda", torch_dtype=torch.bfloat16)
    w = load_wrapper(cfg)                     # CARMEN original: sin LoRA
    w.model.eval()
    out = []
    for (db, rec), inst in feats.groupby(["db", "rec"]):
        x = signal(pre / "signals", db, rec)
        cb, mb = chronos_blocks(x, pipe, cfg), carmen_mse_blocks(x, w, cfg)
        inst = inst.copy()
        inst["nll_chronos"] = agg_simple(cb, inst, "nll_chronos", cfg) if len(cb) else np.nan
        inst["mse_carmen"] = agg_simple(mb, inst, "mse_carmen", cfg) if len(mb) else np.nan
        out.append(inst)
    pd.concat(out).to_parquet(local(STAGE, "features_all.parquet"))


if __name__ == "__main__":
    run_stage(STAGE, main)
