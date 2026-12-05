"""Etapa 10 — conjuntos FIJOS de validación y test (tamaño acotado en config.eval_sets).

Solo se descargan estos sujetos; el entrenamiento va por streaming (s11) con sujetos de train.
Salida (mismo formato que usan s05-s07):
  signals/<db>/<rec>.npy · index.parquet (con split) · sqi.parquet · G1_counts.csv
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import threading
import time

import numpy as np
import pandas as pd

from common.prep import process
from common.sources import fetch, subjects_in
from common.store import local, push, run_stage

STAGE = "s10_eval_sets"


def main(cfg: dict) -> None:
    rng = np.random.default_rng(cfg["seed"])
    jobs = []
    for db, sizes in cfg["eval_sets"].items():
        for split in ("val", "test"):
            pool = subjects_in(db, split, cfg)
            rng.shuffle(pool)
            # margen por base: en MIMIC ~40-50 % de los sujetos no tienen ABP útil (visto en la prueba)
            jobs += [(db, split, s) for s in pool[: int(sizes[split] * cfg["eval_margin"][db])]]
    need = {(db, sp): cfg["eval_sets"][db][sp] for db in cfg["eval_sets"] for sp in ("val", "test")}
    got = {k: 0 for k in need}
    lock = threading.Lock()
    idxs, sqis = [], []
    t_last = time.time()

    def one(job):
        db, split, subj = job
        with lock:
            if got[(db, split)] >= need[(db, split)]:
                return
        r = fetch(db, subj, cfg, np.random.default_rng(int(hashlib.sha256(subj.encode()).hexdigest()[:8], 16)))
        if r is None:
            return
        x, idx, sqi = process(r["abp"], r["fs"], cfg, r["vaso"])
        # diagnóstico por registro: permite ver si faltan eventos por la señal o por la definición
        m1 = np.nanmean(x[: len(x) // 100 * 100].reshape(-1, 100), 1) if len(x) >= 100 else np.array([np.nan])
        print(f"[{db}/{split}] {subj}: {len(x)/360000:.1f} h, válido {sqi.valid.mean()*100 if len(sqi) else 0:.0f} %, "
              f"PAM~min {np.nanpercentile(m1, 1) if np.isfinite(m1).any() else float('nan'):.0f}, "
              f"min<75 {int(np.nansum(m1 < 75) / 60)}, eventos T75 "
              f"{int(idx[idx['T'] == 75].n_onsets.iloc[0]) if len(idx) else 0}", flush=True)
        if idx.empty or not idx.eligible.any():
            return
        rec = r.get("rec", subj)
        with lock:
            if got[(db, split)] >= need[(db, split)]:
                return
            got[(db, split)] += 1
        f = local(STAGE, "signals", db, f"{rec}.npy")
        np.save(f, x.astype(np.float16))
        idx[["db", "rec", "subject", "split"]] = db, rec, subj, split
        sqi[["db", "rec", "subject"]] = db, rec, subj
        with lock:
            idxs.append(idx); sqis.append(sqi)

    with cf.ThreadPoolExecutor(cfg["stream"]["download_workers"]) as ex:
        for i, _ in enumerate(ex.map(one, jobs)):
            if time.time() - t_last > 600:
                local(STAGE, "progress.json").write_text(json.dumps({"got": {f"{a}/{b}": v for (a, b), v in got.items()},
                                                                      "need": {f"{a}/{b}": v for (a, b), v in need.items()}}))
                push(cfg, STAGE); t_last = time.time()

    idx, sqi = pd.concat(idxs, ignore_index=True), pd.concat(sqis, ignore_index=True)
    idx.to_parquet(local(STAGE, "index.parquet"))
    sqi.to_parquet(local(STAGE, "sqi.parquet"))
    g1 = (idx[idx.eligible].groupby(["db", "split", "T"])
          .agg(records=("rec", "nunique"), instants=("t_s", "size"), positives_h5=("y_h5", "sum")))
    ev = idx.groupby(["db", "split", "T", "rec"]).n_onsets.first().groupby(["db", "split", "T"]).sum()
    g1["events"] = ev
    g1.to_csv(local(STAGE, "G1_counts.csv"))
    print(g1)


if __name__ == "__main__":
    run_stage(STAGE, main)
