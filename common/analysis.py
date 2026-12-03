"""Modelos preespecificados (regresiones logísticas) y métricas. Compartido por las etapas 07 y 08."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = {
    "B0": ["map_now", "map_slope"],
    "M1": ["map_now", "map_slope", "nll"],
    "M2": ["map_now", "map_slope", "H", "D"],
    "M3": ["map_now", "map_slope", "LR"],
    "C1": ["map_now", "map_slope", "nll_chronos"],
    "C2": ["map_now", "map_slope", "mse_carmen"],
}


def fit(df: pd.DataFrame, cols: list[str], y: str):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    m.fit(df[cols], df[y])
    return m


def complete(df: pd.DataFrame) -> pd.DataFrame:
    """Mismo conjunto de instantes para todos los modelos (comparación pareada)."""
    need = sorted({c for v in MODELS.values() for c in v if c in df.columns})
    return df[df.eligible].dropna(subset=need)


def coefs(m, cols) -> dict:
    lr = m[-1]
    return dict(zip(cols, lr.coef_[0].tolist())) | {"intercept": float(lr.intercept_[0])}


def boot_delta_auc(df: pd.DataFrame, p_a: np.ndarray, p_b: np.ndarray, y: str, B: int, seed: int,
                   cluster: str = "subject") -> dict:
    """ΔAUROC (a − b) con IC 95 % por bootstrap de clústeres (sujeto o registro)."""
    rng = np.random.default_rng(seed)
    yv = df[y].to_numpy()
    groups = df[cluster].to_numpy()
    ug = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in ug}
    est = roc_auc_score(yv, p_a) - roc_auc_score(yv, p_b)
    ds = []
    for _ in range(B):
        ii = np.concatenate([pos[g] for g in rng.choice(ug, len(ug))])
        if yv[ii].min() == yv[ii].max():
            continue
        ds.append(roc_auc_score(yv[ii], p_a[ii]) - roc_auc_score(yv[ii], p_b[ii]))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return {"delta_auroc": est, "ci_low": lo, "ci_high": hi, "n_boot": len(ds)}


def operating(df: pd.DataFrame, p: np.ndarray, y: str, thr: float, horizon_min: int, step_s: int) -> dict:
    """Métricas operativas con un umbral fijo: sensibilidad por evento, VPP, alarmas/hora, anticipación."""
    alarm = p >= thr
    yv = df[y].to_numpy().astype(bool)
    hours = len(df) * step_s / 3600
    # sensibilidad por evento: un evento cuenta como detectado si hubo alarma en su ventana previa
    ev = df.assign(alarm=alarm).loc[yv].groupby(["db", "rec", "T"]).alarm.any()
    return {"threshold": float(thr),
            "sens_instant": float(alarm[yv].mean()) if yv.any() else np.nan,
            "sens_event_approx": float(ev.mean()) if len(ev) else np.nan,
            "ppv": float(yv[alarm].mean()) if alarm.any() else np.nan,
            "alarms_per_hour": float(alarm.sum() / hours) if hours else np.nan}


def threshold_for_sensitivity(p: np.ndarray, y: np.ndarray, target: float) -> float:
    pos = np.sort(p[y.astype(bool)])
    return float(pos[int((1 - target) * len(pos))]) if len(pos) else 0.5


def summary_aucs(df: pd.DataFrame, preds: dict, y: str) -> pd.DataFrame:
    rows = []
    for k, p in preds.items():
        rows.append({"model": k, "auroc": roc_auc_score(df[y], p), "auprc": average_precision_score(df[y], p)})
    return pd.DataFrame(rows)


def strata_auc(df: pd.DataFrame, score: np.ndarray, y: str, strata: list, T: float) -> pd.DataFrame:
    rows = []
    for lo, hi in strata:
        lo = T + 5 if lo is None else lo
        hi = 80 if hi is None else hi
        m = (df.map_now >= lo) & (df.map_now < hi)
        if m.sum() > 50 and df.loc[m, y].nunique() == 2:
            rows.append({"stratum": f"{lo}-{hi}", "n": int(m.sum()), "events": int(df.loc[m, y].sum()),
                         "auroc_score": roc_auc_score(df.loc[m, y], score[m.to_numpy()])})
    return pd.DataFrame(rows)
