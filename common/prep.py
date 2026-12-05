"""Preprocesado de UN registro en memoria: 100 Hz, SQI por bloque, PAM, eventos, instantes y ventanas.
Lo usan el streaming de entrenamiento (s11), los conjuntos fijos de evaluación (s10) y el Clínic (s08)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import signal as S


def process(abp: np.ndarray, fs_in: float, cfg: dict, vaso: dict | None = None) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Devuelve (x100 con NaN en bloques no válidos, índice de instantes para todas las T, SQI por bloque)."""
    s, e = cfg["signal"], cfg["events"]
    x = S.resample(abp.astype(float), fs_in, s["fs_target"])
    fs = s["fs_target"]
    sqi = S.block_sqi(x, fs, s["block_s"], s["sqi"])
    n = int(s["block_s"] * fs)
    valid = np.repeat(sqi.valid.to_numpy(), n)
    valid = np.concatenate([valid, np.zeros(len(x) - len(valid), bool)])
    x[~valid] = np.nan
    m = S.map_series(x, fs, e["map_smooth_s"])
    vstarts = S.vaso_starts_from_rates(vaso) if vaso else None

    frames = []
    for T in [e["primary_threshold"], *e["sensitivity_thresholds"]]:
        on = S.detect_onsets(m, T, e)
        sp = S.event_spans(m, T, on)
        idx = S.prediction_index(m, on, sp, T, cfg, vstarts)
        idx["T"], idx["n_onsets"] = T, len(on)
        if vstarts is not None and T == e["primary_threshold"]:
            comp = np.array(sorted(set(on) | set(vstarts)))
            for h in e["horizons_min"]:
                idx[f"y_comp_h{h}"] = [int(((comp > t) & (comp <= t + h * 60)).any()) for t in idx.t_s]
        frames.append(idx)
    idx = pd.concat(frames, ignore_index=True)
    if idx.empty:                      # registro más corto que el contexto: sin instantes de predicción
        idx = pd.DataFrame(columns=["t_s", "map_now", "map_slope", "eligible", "win_type", "T", "n_onsets"])
    return x.astype(np.float32), idx, sqi


def windows_ending(x100: np.ndarray, t_s: np.ndarray, length_s: int) -> np.ndarray:
    """Ventanas de `length_s` s que terminan en cada t_s, solo las limpias (sin NaN)."""
    n = length_s * 100
    out = [x100[int(t * 100) - n:int(t * 100)] for t in t_s if int(t * 100) - n >= 0]
    out = [w for w in out if len(w) == n and np.isfinite(w).all()]
    return np.stack(out).astype(np.float32) if out else np.zeros((0, n), np.float32)


def random_windows(x100: np.ndarray, k: int, length_s: int, rng: np.random.Generator) -> np.ndarray:
    n, out = length_s * 100, []
    if len(x100) <= n:
        return np.zeros((0, n), np.float32)
    for _ in range(k * 4):
        s = int(rng.integers(0, len(x100) - n))
        w = x100[s:s + n]
        if np.isfinite(w).all():
            out.append(w)
        if len(out) == k:
            break
    return np.stack(out).astype(np.float32) if out else np.zeros((0, n), np.float32)


def training_windows(x100: np.ndarray, idx: pd.DataFrame, cfg: dict, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Ventanas de entrenamiento de un registro: 'random' (fase A), 'stable' y 'pre' (cabezas B y C)."""
    s, T = cfg["signal"], cfg["events"]["primary_threshold"]
    L = s["score_context_s"] + s["block_s"]
    d = idx[idx["T"] == T] if len(idx) else idx
    if d.empty:
        return {"random": random_windows(x100, cfg["stream"]["random_per_record"], 60, rng),
                "stable": np.zeros((0, L * 100), np.float32), "pre": np.zeros((0, L * 100), np.float32)}
    return {"random": random_windows(x100, cfg["stream"]["random_per_record"], 60, rng),
            "stable": windows_ending(x100, d[d.win_type == "stable"].t_s.to_numpy(), L),
            "pre": windows_ending(x100, d[d.win_type == "pre_event"].t_s.to_numpy(), L)}
