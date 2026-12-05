"""Diagnóstico de la definición de evento sobre los registros ya descargados en s10.

Para cada base y umbral T, cuenta cuántas caídas sobreviven a cada criterio, en orden:
  1. cruces de T hacia abajo (cualquier duración)
  2. ... sostenidos >= min_duration_s
  3. ... con los pre_normal_min previos a >= T+margin en >= pre_normal_frac del tiempo
  4. ... y fuera del periodo refractario  (= eventos que cuenta el pipeline)
Además: % de bloques descartados por el SQI en los minutos con PAM < T (¿se pierde la hipotensión?).

    ABP_NO_STORE=1 ABP_SMOKE=1 python -m gates.diag_events
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import signal as S
from common.store import load_config, local


def main() -> None:
    cfg = load_config()
    e = cfg["events"]
    root = local("s10_eval_sets", "signals")
    sqi = pd.read_parquet(local("s10_eval_sets", "sqi.parquet"))
    rows = []
    for f in sorted(root.glob("*/*.npy")):
        db, rec = f.parent.name, f.stem
        x = np.load(f).astype(float)
        m = S.map_series(x, 100, e["map_smooth_s"])            # x ya trae NaN en bloques no válidos
        q = sqi[(sqi.db == db) & (sqi.rec == rec)]
        for T in [e["primary_threshold"], *e["sensitivity_thresholds"]]:
            below = np.nan_to_num(m, nan=np.inf) < T
            starts = np.where(below & ~np.r_[False, below[:-1]])[0]
            dur = e["min_duration_s"]
            sustained = [i for i in starts if below[i:i + dur].all()]
            pre = e["pre_normal_min"] * 60
            prenorm = [i for i in sustained if i >= pre and
                       np.mean(np.nan_to_num(m[i - pre:i], nan=-np.inf) >= T + e["pre_normal_margin"]) >= e["pre_normal_frac"]]
            onsets = S.detect_onsets(m, T, e)
            # bloques del SQI que caen en minutos con PAM < T (PAM de la señal SIN filtrar no está; aprox. por vecindad)
            rows.append({"db": db, "rec": rec, "T": T, "min_below": int(np.nansum(m < T) / 60),
                         "1_cruces": len(starts), "2_sostenidos": len(sustained),
                         "3_prenormal": len(prenorm), "4_eventos": len(onsets),
                         "sqi_invalid_%": round(100 * (1 - q.valid.mean()), 1) if len(q) else np.nan,
                         "sqi_damped_%": round(100 * (q.reason == "damped").mean(), 1) if len(q) else np.nan})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.groupby(["db", "T"])[["min_below", "1_cruces", "2_sostenidos", "3_prenormal", "4_eventos"]].sum())
    print("\nSQI por base (media por registro):")
    print(df[df["T"] == e["primary_threshold"]].groupby("db")[["sqi_invalid_%", "sqi_damped_%"]].mean().round(1))
    out = local("s10_eval_sets", "diag_events.csv")
    df.to_csv(out, index=False)
    print("\ndetalle por registro:", out)


if __name__ == "__main__":
    main()
