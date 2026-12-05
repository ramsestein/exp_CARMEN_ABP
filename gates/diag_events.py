"""Diagnóstico de la definición de evento, SOLO con sujetos de TRAIN (no se mira validación ni test).

Descarga `--n` sujetos de train por base (no los guarda), calcula la PAM y compara definiciones
candidatas: cuántas caídas sostenidas captura cada una y cuántos eventos salen por 10 h de registro.

    ABP_NO_STORE=1 python -m gates.diag_events --n 20
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import hashlib

import numpy as np
import pandas as pd

from common import signal as S
from common.sources import fetch, subjects_in
from common.store import load_config, local

CANDIDATES = {
    "D0 original":                         {},
    "D1 huecos no penalizan":              {"prenormal_valid_only": True},
    "D2 = D1 + sostenido 80 %":            {"prenormal_valid_only": True, "sustain_mode": "frac", "sustain_frac": 0.8},
    "D3 = D2 + mediana previa >= T+5":     {"prenormal_valid_only": True, "sustain_mode": "frac", "sustain_frac": 0.8,
                                            "prenormal_mode": "median"},
    "D4 = D2 + 90 % previo >= T (sin +5)": {"prenormal_valid_only": True, "sustain_mode": "frac", "sustain_frac": 0.8,
                                            "pre_normal_margin": 0},
}


def map_of(db: str, subj: str, cfg: dict):
    seed = int(hashlib.sha256(subj.encode()).hexdigest()[:8], 16)
    r = fetch(db, subj, cfg, np.random.default_rng(seed))
    if r is None:
        return None
    s, e = cfg["signal"], cfg["events"]
    x = S.resample(r["abp"].astype(float), r["fs"], s["fs_target"])
    q = S.block_sqi(x, 100, s["block_s"], s["sqi"])
    n = int(s["block_s"] * 100)
    v = np.concatenate([np.repeat(q.valid.to_numpy(), n), np.zeros(len(x) - len(q) * n, bool)])
    x[~v] = np.nan
    return db, subj, S.map_series(x, 100, e["map_smooth_s"]), q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="sujetos de TRAIN por base")
    a = ap.parse_args()
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"] + 99)
    jobs = []
    for db in cfg["eval_sets"]:
        pool = subjects_in(db, "train", cfg)
        rng.shuffle(pool)
        jobs += [(db, s) for s in pool[: int(a.n * 1.5)]]
    maps, got = [], {db: 0 for db in cfg["eval_sets"]}
    with cf.ThreadPoolExecutor(8) as ex:
        for res in ex.map(lambda j: map_of(*j, cfg), jobs):
            if res and got[res[0]] < a.n:
                got[res[0]] += 1
                maps.append(res)
                print(f"  {res[0]}/{res[1]}: {np.isfinite(res[2]).sum()/3600:.1f} h válidas", flush=True)

    rows = []
    for name, over in CANDIDATES.items():
        e = copy.deepcopy(cfg["events"]) | over
        for db, subj, m, q in maps:
            for T in [cfg["events"]["primary_threshold"], *cfg["events"]["sensitivity_thresholds"]]:
                below = np.where(np.isfinite(m), m, np.inf) < T
                starts = np.where(below & ~np.r_[False, below[:-1]])[0]
                e_s = e | {"pre_normal_min": 0, "refractory_min": 0}       # solo el criterio de sostenido
                sus = [i for i in starts if i + e["min_duration_s"] < len(m)
                       and S.detect_onsets(m[max(0, i - 1):i + e["min_duration_s"] + 1], T, e_s)]
                on = S.detect_onsets(m, T, e)
                rows.append({"def": name, "db": db, "T": T, "h": np.isfinite(m).sum() / 3600,
                             "sostenidas": len(sus), "eventos": len(on), "registros_con_evento": int(len(on) > 0)})
    df = pd.DataFrame(rows)
    g = df.groupby(["def", "db", "T"]).agg(h=("h", "sum"), sostenidas=("sostenidas", "sum"),
                                         eventos=("eventos", "sum"), reg_con_evento=("registros_con_evento", "sum"))
    g["eventos_por_10h"] = (10 * g.eventos / g.h).round(2)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    print(f"\nSujetos de TRAIN: {got}\n")
    print(g.drop(columns="h"))
    q = pd.concat([m[3] for m in maps])
    print("\nMotivos de descarte del SQI (% de bloques):")
    print((q.reason.value_counts(normalize=True) * 100).round(1))
    df.to_csv(local("diag", "diag_events_train.csv"), index=False)


if __name__ == "__main__":
    main()
