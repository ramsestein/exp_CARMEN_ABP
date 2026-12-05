"""Etapa 08 — validación externa en Barcelona SICU Signals (Hospital Clínic).

Solo corre si existe el LOCK (gates/lock.py): tag de Git + hashes que coinciden.
Mismo preprocesado, mismas cabezas, mismos coeficientes y umbrales: aquí no se ajusta nada.
Medidas: recall por evento y alarmas/hora (cota superior de falsos positivos) + ΔAUROC descriptivo.
"""
from __future__ import annotations

import json
import subprocess

import joblib
import numpy as np
import pandas as pd

from common import analysis as A
from common.store import LOCAL, local, pull, run_stage
from gates.lock import verify_lock
from common.prep import process
from stages.s11_train_stream import load_backbone
from stages.s05_features import aggregate, load_heads, score_record
from common.windows import signal

STAGE = "s08_clinic"


def download_clinic(cfg: dict) -> pd.DataFrame:
    import vitaldb
    d = cfg["data"]["clinic"]
    raw = LOCAL / "clinic_raw"
    raw.mkdir(parents=True, exist_ok=True)
    subprocess.run(["wget", "-r", "-N", "-c", "-np", "-nH", "--cut-dirs=3", "-q", "-P", str(raw), d["pn_url"]],
                   check=True)
    out = local(STAGE, "npz")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted((raw / "vitals").glob("*.vital")):
        vf = vitaldb.VitalFile(str(f))
        names = [n for n in vf.get_track_names() if n.split("/")[-1] == d["art_track"]]
        if not names:
            continue
        x = vf.to_numpy([names[0]], 1 / 125)[:, 0]
        g = out / f"{f.stem}.npz"
        np.savez_compressed(g, abp=x.astype(np.float32), fs=125.0)
        # sin identificador de paciente: el clúster para el bootstrap es el registro
        rows.append({"db": "clinic", "rec": f.stem, "subject": f.stem, "file": str(g), "ok": True})
    return pd.DataFrame(rows)


def main(cfg: dict) -> None:
    verify_lock(cfg)                                   # G3: sin LOCK no se toca el Clínic
    for st in ("s11_train_stream", "s07_analysis"):
        pull(cfg, st)
    inv = download_clinic(cfg)
    idxs = []
    for r in inv.to_dict("records"):
        z = np.load(r["file"])
        x, idx, _ = process(z["abp"], float(z["fs"]), cfg)
        np.save(local(STAGE, "signals", "clinic", f'{r["rec"]}.npy'), x.astype(np.float16))
        idx[["db", "rec", "subject", "split"]] = "clinic", r["rec"], r["subject"], "external"
        idxs.append(idx)
    idx = pd.concat(idxs, ignore_index=True)
    w = load_backbone(cfg)
    heads = load_heads(cfg, w)
    feats = []
    for (db, rec), inst in idx.groupby(["db", "rec"]):
        blocks = score_record(signal(local(STAGE, "signals"), db, rec), w, heads, cfg)
        if len(blocks):
            feats.append(aggregate(blocks, inst, cfg))
    df = pd.concat(feats, ignore_index=True)
    df.to_parquet(local(STAGE, "features.parquet"))

    frozen = joblib.load(local("s07_analysis", "models.joblib"))
    prim = json.load(open(local("s07_analysis", "report.json")))["primary"]
    results = []
    for key, models in frozen.items():
        T, h = int(key.split("_")[0][1:]), int(key.split("_")[1][1:])
        y = f"y_h{h}"
        d = df[(df["T"] == T) & df.eligible].dropna(subset=["map_now", "map_slope", "nll", "H", "D", "LR"])
        if d[y].nunique() < 2:
            continue
        p = {k: m.predict_proba(d[A.MODELS[k]])[:, 1] for k, m in models.items() if k in ("B0", "M1", "M2", "M3")}
        r = {"T": T, "h": h, "n_instants": len(d), "n_events": int(d[y].sum()), "n_records": d.rec.nunique(),
             "aucs": A.summary_aucs(d, p, y).to_dict("records"),
             "delta_M1_vs_B0": A.boot_delta_auc(d, p["M1"], p["B0"], y, cfg["analysis"]["bootstrap"],
                                                cfg["seed"], cluster="rec")}
        if key == f'T{cfg["events"]["primary_threshold"]}_h{cfg["events"]["horizons_min"][0]}':
            for k in ("B0", "M1"):
                r[f"operating_{k}"] = A.operating(d, p[k], y, prim[f"operating_{k}"]["threshold"], h,
                                                  cfg["signal"]["step_s"])
        results.append(r)
    json.dump(results, open(local(STAGE, "external_report.json"), "w"), indent=2, default=float)
    print(json.dumps(results, indent=2, default=float)[:4000])


if __name__ == "__main__":
    run_stage(STAGE, main)
