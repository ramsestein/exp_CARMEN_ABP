"""Etapa 07 — análisis interno (VitalDB + MIMIC-III WDB): primario, secundarios y sensibilidad.

Ajuste: train+val. Evaluación: test. Nada se reajusta en test.
Salida: models.joblib (coeficientes congelados para el LOCK), results/*.csv, report.json
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from common import analysis as A
from common.store import local, pull, run_stage

STAGE = "s07_analysis"


def run_setting(df: pd.DataFrame, cfg: dict, T: int, h: int, label: str = None, tag: str = "") -> dict:
    y = label or f"y_h{h}"
    d = A.complete(df[df["T"] == T])
    fitset, test = d[d.split == "val"], d[d.split == "test"]   # train va por streaming: B0/M1-M3 se ajustan en val
    if test[y].nunique() < 2 or fitset[y].nunique() < 2:
        return None
    models, preds = {}, {}
    for k, cols in A.MODELS.items():
        if all(c in d.columns for c in cols):
            models[k] = A.fit(fitset, cols, y)
            preds[k] = models[k].predict_proba(test[cols])[:, 1]
    res = {"T": T, "h": h, "label": y, "tag": tag,
           "n_test_instants": len(test), "n_test_pos": int(test[y].sum()),
           "n_test_subjects": int(test.subject.nunique()),
           "aucs": A.summary_aucs(test, preds, y).to_dict("records"),
           "coefs": {k: A.coefs(m, A.MODELS[k]) for k, m in models.items()}}
    B, seed = cfg["analysis"]["bootstrap"], cfg["seed"]
    for k in [m for m in ("M1", "M2", "M3", "C1", "C2") if m in preds]:
        res[f"delta_{k}_vs_B0"] = A.boot_delta_auc(test, preds[k], preds["B0"], y, B, seed)
    if "M3" in preds and "M1" in preds:
        res["delta_M3_vs_M1"] = A.boot_delta_auc(test, preds["M3"], preds["M1"], y, B, seed)
    # umbral operativo fijado en validación (sensibilidad objetivo) y aplicado en test
    val = d[d.split == "val"]
    for k in ("B0", "M1"):
        thr = A.threshold_for_sensitivity(models[k].predict_proba(val[A.MODELS[k]])[:, 1], val[y].to_numpy(),
                                          cfg["analysis"]["alarm_sensitivity_target"])
        res[f"operating_{k}"] = A.operating(test, preds[k], y, thr, h, cfg["signal"]["step_s"])
    res["strata_nll"] = A.strata_auc(test, test.nll.to_numpy(), y, cfg["analysis"]["map_strata"], T).to_dict("records")
    return res, models


def main(cfg: dict) -> None:
    src = pull(cfg, "s06_comparators")
    df = pd.read_parquet(src / "features_all.parquet")
    pull(cfg, "s10_eval_sets")
    T0, H = cfg["events"]["primary_threshold"], cfg["events"]["horizons_min"]
    report, frozen = {"primary": None, "secondary": [], "sensitivity": []}, {}

    prim, models = run_setting(df, cfg, T0, H[0], tag="primary")
    report["primary"] = prim
    frozen[f"T{T0}_h{H[0]}"] = models

    for T in [T0, *cfg["events"]["sensitivity_thresholds"]]:
        for h in H:
            if (T, h) == (T0, H[0]):
                continue
            r = run_setting(df, cfg, T, h, tag="sensitivity")
            if r:
                report["sensitivity"].append(r[0]); frozen[f"T{T}_h{h}"] = r[1]
    for db in ("vitaldb", "mimic3wdb"):
        r = run_setting(df[df.db == db], cfg, T0, H[0], tag=f"only_{db}")
        if r:
            report["sensitivity"].append(r[0])
    # secundario 3: contaminación por tratamiento (VitalDB): evento compuesto
    if "y_comp_h5" in df.columns:
        r = run_setting(df[df.db == "vitaldb"], cfg, T0, H[0], label=f"y_comp_h{H[0]}", tag="vitaldb_composite")
        if r:
            report["secondary"].append(r[0])
    # análisis negativo de artefactos: NLL por motivo de SQI
    sqi = pd.read_parquet(local("s10_eval_sets", "sqi.parquet"))
    report["artifact_reasons"] = sqi.reason.value_counts().to_dict()

    joblib.dump(frozen, local(STAGE, "models.joblib"))
    json.dump(report, open(local(STAGE, "report.json"), "w"), indent=2, default=float)
    p = report["primary"]["delta_M1_vs_B0"]
    print(f"PRIMARIO ΔAUROC(M1−B0) = {p['delta_auroc']:.4f} [{p['ci_low']:.4f}, {p['ci_high']:.4f}]")


if __name__ == "__main__":
    run_stage(STAGE, main)
