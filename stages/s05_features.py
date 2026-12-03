"""Etapa 05 — sorpresa por bloque de 6 s y agregación por instante de predicción.

Bloques: cada 6 s, contexto causal de `score_context_s` s (solo pasado) -> NLL, H, D bajo la
cabeza estable y NLL bajo la cabeza pre-evento. Instantes: media de los bloques de los últimos
`context_s` s + pendiente de la NLL. LR = NLL_estable - NLL_pre = log p(x|pre) - log p(x|estable).
Se reutiliza tal cual en la etapa 08 (Clínic).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from common.model import ProbHead, quantize_target, surprise
from common.store import local, pull, run_stage
from common.windows import clean, signal
from stages.s04_heads import encode, load_backbone

STAGE = "s05_features"


def load_heads(cfg: dict, w, src_stage: str = "s04_heads") -> dict[str, ProbHead]:
    s, hc = cfg["signal"], cfg["train"]["head"]
    heads = {}
    for name in ("stable", "pre"):
        h = ProbHead(w.d_model, n_out=s["block_s"] * s["head_fs"], n_bins=hc["n_bins"]).cuda()
        h.load_state_dict(torch.load(local(src_stage, f"head_{name}.pt"), map_location="cuda"))
        heads[name] = h.eval()
    return heads


@torch.no_grad()
def score_record(x: np.ndarray, w, heads, cfg: dict, batch: int = 256) -> pd.DataFrame:
    s, hc = cfg["signal"], cfg["train"]["head"]
    fs, L = 100, (s["score_context_s"] + s["block_s"]) * 100
    ends = np.arange(L, len(x) + 1, s["block_s"] * fs)
    ok = [e for e in ends if clean(x[e - L:e])]
    rows = []
    for i in range(0, len(ok), batch):
        es = ok[i:i + batch]
        xb = torch.from_numpy(np.stack([np.asarray(x[e - L:e], dtype=np.float32) for e in es])).cuda()
        h, st, tgt, mu, sd = encode(w, xb, cfg)
        y = quantize_target(tgt, mu, sd, hc["n_bins"], hc["clip_sd"])
        a = surprise(heads["stable"](h, st), y)
        b = surprise(heads["pre"](h, st), y)
        for j, e in enumerate(es):
            rows.append({"b_end_s": e / fs, "nll": float(a["nll"][j]), "H": float(a["H"][j]),
                         "D": float(a["D"][j]), "nll_pre": float(b["nll"][j])})
    return pd.DataFrame(rows)


def aggregate(blocks: pd.DataFrame, instants: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    W = cfg["signal"]["context_s"]
    b = blocks.sort_values("b_end_s")
    t_b = b.b_end_s.to_numpy()
    out = []
    for t in instants.t_s.to_numpy():
        lo, hi = np.searchsorted(t_b, t - W, "right"), np.searchsorted(t_b, t, "right")
        g = b.iloc[lo:hi]
        if len(g) < 0.5 * W / cfg["signal"]["block_s"]:          # < 50 % de bloques válidos
            out.append({"nll": np.nan, "H": np.nan, "D": np.nan, "dnll": np.nan, "LR": np.nan, "n_blocks": len(g)})
            continue
        slope = np.polyfit((g.b_end_s - t) / 60.0, g.nll, 1)[0]
        out.append({"nll": g.nll.mean(), "H": g.H.mean(), "D": g.D.mean(), "dnll": slope,
                    "LR": (g.nll - g.nll_pre).mean(), "n_blocks": len(g)})
    return pd.concat([instants.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def main(cfg: dict) -> None:
    pre = pull(cfg, "s02_preprocess")
    pull(cfg, "s03_pretrain"); pull(cfg, "s04_heads")
    idx = pd.read_parquet(pre / "index.parquet")
    idx = idx[idx.split.isin(["train", "val", "test"]) & idx.db.isin(["vitaldb", "mimic3wdb"])]
    # train también: los coeficientes de B0/M1-M3 se ajustan en train+val (se submuestrea train)
    recs = idx[["db", "rec", "split"]].drop_duplicates()
    tr = recs[recs.split == "train"]
    recs = pd.concat([recs[recs.split != "train"], tr.sample(min(len(tr), 800), random_state=cfg["seed"])])
    w = load_backbone(cfg)
    heads = load_heads(cfg, w)
    feats = []
    for r in recs.itertuples(index=False):
        x = signal(pre / "signals", r.db, r.rec)
        blocks = score_record(x, w, heads, cfg)
        blocks[["db", "rec"]] = r.db, r.rec
        blocks.to_parquet(local(STAGE, "blocks", f"{r.db}__{r.rec}.parquet"))
        inst = idx[(idx.db == r.db) & (idx.rec == r.rec)]
        if len(blocks) and len(inst):
            feats.append(aggregate(blocks, inst, cfg))
    pd.concat(feats, ignore_index=True).to_parquet(local(STAGE, "features.parquet"))


if __name__ == "__main__":
    run_stage(STAGE, main)
