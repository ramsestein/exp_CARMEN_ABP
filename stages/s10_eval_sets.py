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
import warnings

import numpy as np
import pandas as pd

from common.prep import process
from common.sources import fetch, subjects_in
from common.store import local, pull, push, run_stage

STAGE = "s10_eval_sets"


def fetch_retry(db, subj, cfg, rng, tries=4):
    """PhysioNet/VitalDB fallan de vez en cuando (timeouts): reintenta con espera creciente y, si no, se salta el sujeto."""
    for k in range(tries):
        try:
            return fetch(db, subj, cfg, rng)
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                print(f"[s10] {db}/{subj}: se salta tras {tries} intentos ({type(e).__name__})", flush=True)
                return "error"
            time.sleep(10 * 2 ** k)


def main(cfg: dict) -> None:
    pull(cfg, STAGE)                                  # reanuda: registros ya aceptados + sujetos ya vistos
    recs_dir = local(STAGE, "recs", "x").parent
    seen_f = local(STAGE, "seen.txt")
    seen = set(seen_f.read_text().split()) if seen_f.exists() else set()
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
    for f in recs_dir.glob("*.idx.parquet"):           # lo aceptado en ejecuciones anteriores
        d = pd.read_parquet(f, columns=["db", "split"]).iloc[0]
        got[(d.db, d.split)] += 1
    print("[s10] reanudo con", {f"{a}/{b}": v for (a, b), v in got.items()}, flush=True)
    lock = threading.Lock()
    t_last = time.time()
    warnings.filterwarnings("ignore", message="Mean of empty slice")

    def one(job):
        db, split, subj = job
        key = f"{db}:{subj}"
        with lock:
            if got[(db, split)] >= need[(db, split)] or key in seen:
                return
        r = fetch_retry(db, subj, cfg, np.random.default_rng(int(hashlib.sha256(subj.encode()).hexdigest()[:8], 16)))
        if r == "error":
            return                                    # no se marca como visto: se reintentará si se relanza
        with lock:
            seen.add(key)
            with open(seen_f, "a") as fh:
                fh.write(key + "\n")
        if r is None:
            return
        try:
            x, idx, sqi = process(r["abp"], r["fs"], cfg, r["vaso"])
        except Exception as e:  # noqa: BLE001  un registro raro no debe tumbar 3 h de descarga
            print(f"[{db}/{split}] {subj}: descartado, error al procesar: {e!r}", flush=True)
            return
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
        np.save(local(STAGE, "signals", db, f"{rec}.npy"), x.astype(np.float16))
        idx[["db", "rec", "subject", "split"]] = db, rec, subj, split
        sqi[["db", "rec", "subject"]] = db, rec, subj
        idx.to_parquet(recs_dir / f"{db}__{rec}.idx.parquet")       # persistido por registro: reanudable
        sqi.to_parquet(recs_dir / f"{db}__{rec}.sqi.parquet")

    with cf.ThreadPoolExecutor(cfg["stream"]["eval_download_workers"]) as ex:
        for _ in ex.map(one, jobs):
            if time.time() - t_last > 600:
                local(STAGE, "progress.json").write_text(json.dumps({"got": {f"{a}/{b}": v for (a, b), v in got.items()},
                                                                      "need": {f"{a}/{b}": v for (a, b), v in need.items()}}))
                push(cfg, STAGE); t_last = time.time()
    short = {f"{a}/{b}": f"{got[(a, b)]}/{need[(a, b)]}" for (a, b) in need if got[(a, b)] < need[(a, b)]}
    if short:
        print("[s10] AVISO: conjuntos por debajo del objetivo (sube eval_margin):", short, flush=True)
    idxs = [pd.read_parquet(f) for f in sorted(recs_dir.glob("*.idx.parquet"))]
    sqis = [pd.read_parquet(f) for f in sorted(recs_dir.glob("*.sqi.parquet"))]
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
