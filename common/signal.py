"""Procesado de la onda ABP: remuestreo, SQI, PAM, eventos y ventanas.

Todo se calcula desde la onda arterial; nunca desde las numéricas del monitor
(en Barcelona SICU mezclan invasiva y no invasiva).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, resample_poly
from math import gcd


# ---------------------------------------------------------------- remuestreo
def resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Remuestreo polifásico con antialias. Los NaN se interpolan antes y se re-marcan después."""
    nan = np.isnan(x)
    if nan.all():
        return np.full(int(len(x) * fs_out / fs_in), np.nan)
    xi = x.copy()
    if nan.any():
        idx = np.arange(len(x))
        xi[nan] = np.interp(idx[nan], idx[~nan], x[~nan])
    num, den = int(round(fs_out * 1000)), int(round(fs_in * 1000))
    g = gcd(num, den)
    y = resample_poly(xi, num // g, den // g)
    if nan.any():
        mask = resample_poly(nan.astype(float), num // g, den // g) > 0.1
        y[mask[: len(y)]] = np.nan
    return y


# ---------------------------------------------------------------- SQI
def sqi_block(seg: np.ndarray, fs: float, p: dict) -> tuple[bool, str]:
    """Devuelve (válido, motivo). Motivo sirve para el análisis negativo por tipo de artefacto."""
    if np.isnan(seg).mean() > 0.05:
        return False, "missing"
    s = seg[~np.isnan(seg)]
    if s.min() < p["min_mmhg"] or s.max() > p["max_mmhg"]:
        return False, "range"
    w = int(p["flat_min_s"] * fs)
    if len(s) >= w:
        sd = pd.Series(s).rolling(w).std().to_numpy()
        if np.nanmin(sd) < p["flat_sd_mmhg"]:
            return False, "flat_flush_zero"
    if np.abs(np.diff(s)).max() > p["max_jump_mmhg"]:
        return False, "jump"
    peaks, _ = find_peaks(s, distance=int(0.3 * fs), prominence=10)
    troughs, _ = find_peaks(-s, distance=int(0.3 * fs), prominence=10)
    expected = len(s) / fs * 0.5          # >= 30 lpm
    if len(peaks) < expected * (1 - p["max_beat_fail_frac"]) or len(troughs) < 2:
        return False, "beat_detection"
    pp = np.median(s[peaks]) - np.median(s[troughs])
    if pp < p["pp_min"]:
        return False, "damped"
    if pp > p["pp_max"]:
        return False, "pp_high"
    rr = np.diff(peaks) / fs
    if len(rr) > 3 and np.std(rr) / np.mean(rr) > 0.20:
        return True, "irregular_rr"        # válido pero etiquetado (arritmia probable)
    return True, "ok"


def block_sqi(x: np.ndarray, fs: float, block_s: float, p: dict) -> pd.DataFrame:
    n = int(block_s * fs)
    rows = []
    for i in range(len(x) // n):
        ok, why = sqi_block(x[i * n:(i + 1) * n], fs, p)
        rows.append({"block": i, "t0_s": i * block_s, "valid": ok, "reason": why})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- PAM
def map_series(x: np.ndarray, fs: float, smooth_s: float, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """PAM = media móvil de `smooth_s` segundos, remuestreada a 1 Hz. NaN donde la señal no es válida."""
    y = x.astype(float).copy()
    if valid_mask is not None:
        y[~valid_mask] = np.nan
    w = int(smooth_s * fs)
    m = pd.Series(y).rolling(w, min_periods=int(0.8 * w), center=True).mean().to_numpy()
    return m[:: int(fs)]                   # 1 valor por segundo


# ---------------------------------------------------------------- eventos
def detect_onsets(map1hz: np.ndarray, T: float, e: dict) -> list[int]:
    """Inicio de caída: PAM < T sostenida >= min_duration_s, con PAM >= T+margin
    en >= pre_normal_frac de los pre_normal_min previos y sin evento en refractory_min."""
    below = np.nan_to_num(map1hz, nan=np.inf) < T
    dur = e["min_duration_s"]
    pre = e["pre_normal_min"] * 60
    refr = e["refractory_min"] * 60
    onsets, last = [], -10**9
    i = pre
    while i < len(map1hz) - dur:
        if below[i] and (i == 0 or not below[i - 1]) and below[i:i + dur].all():
            w = map1hz[i - pre:i]
            okfrac = np.mean(np.nan_to_num(w, nan=-np.inf) >= T + e["pre_normal_margin"])
            if okfrac >= e["pre_normal_frac"] and i - last >= refr:
                onsets.append(i)
                last = i
                i += dur
                continue
        i += 1
    return onsets


def event_spans(map1hz: np.ndarray, T: float, onsets: list[int]) -> list[tuple[int, int]]:
    spans = []
    for o in onsets:
        j = o
        while j < len(map1hz) and (np.isnan(map1hz[j]) or map1hz[j] < T):
            j += 1
        spans.append((o, j))
    return spans


def grey_plateaus(map1hz: np.ndarray, lo: float, hi: float, min_s: int) -> np.ndarray:
    inband = (map1hz >= lo) & (map1hz < hi)
    out = np.zeros_like(inband)
    run = 0
    for i, v in enumerate(inband):
        run = run + 1 if v else 0
        if run >= min_s:
            out[i - run + 1:i + 1] = True
    return out


# ---------------------------------------------------------------- instantes y ventanas
def prediction_index(map1hz: np.ndarray, onsets: list[int], spans, T: float, cfg: dict,
                     vaso_starts: list[int] | None = None) -> pd.DataFrame:
    """Una fila por instante de predicción (cada step_s), con etiquetas por horizonte
    y el tipo de ventana para entrenamiento. Tiempos en segundos desde el inicio del registro."""
    s, e = cfg["signal"], cfg["events"]
    ctx, step = s["context_s"], s["step_s"]
    n = len(map1hz)
    onsets_a = np.array(onsets, dtype=int)
    grey = grey_plateaus(map1hz, 65, T + e["pre_normal_margin"], e["grey_plateau_min"] * 60)
    vaso = np.array(vaso_starts or [], dtype=int)
    rows = []
    for t in range(ctx, n - 1, step):
        cur = map1hz[t - 1]
        in_event = any(a <= t < b for a, b in spans)
        recovering = any(b <= t < b + e["stable_after_event_min"] * 60 for a, b in spans)
        row = {"t_s": t, "map_now": cur,
               "map_slope": _slope(map1hz[t - ctx:t]),
               "eligible": (not in_event) and (not recovering) and np.isfinite(cur) and cur >= T}
        for h in e["horizons_min"]:
            row[f"y_h{h}"] = int(((onsets_a > t) & (onsets_a <= t + h * 60)).any())
        w = map1hz[t - ctx:t]
        far_before = not ((onsets_a > t) & (onsets_a <= t + e["stable_before_event_min"] * 60)).any()
        no_vaso = not ((vaso >= t - e["vaso_exclusion_min"] * 60) & (vaso <= t + e["vaso_exclusion_min"] * 60)).any()
        stable = (row["eligible"] and far_before and no_vaso and not grey[t - ctx:t].any()
                  and np.nanmin(np.nan_to_num(w, nan=-np.inf)) >= T + e["pre_normal_margin"])
        lo, hi = e["pre_event_window_min"]
        pre_event = row["eligible"] and ((onsets_a >= t + lo * 60) & (onsets_a <= t + hi * 60)).any()
        row["win_type"] = "stable" if stable else ("pre_event" if pre_event else ("grey" if grey[t - 1] else "other"))
        rows.append(row)
    return pd.DataFrame(rows)


def _slope(w: np.ndarray) -> float:
    ok = np.isfinite(w)
    if ok.sum() < 0.5 * len(w):
        return np.nan
    tt = np.arange(len(w))[ok] / 60.0
    return float(np.polyfit(tt, w[ok], 1)[0])   # mmHg/min


def vaso_starts_from_rates(rates: dict[str, np.ndarray]) -> list[int]:
    """Inicio o aumento de cualquier perfusión vasoactiva (series a 1 Hz)."""
    starts = set()
    for r in rates.values():
        r = np.nan_to_num(r, nan=0.0)
        r = pd.Series(r).ffill().to_numpy()
        inc = np.where(np.diff(r) > 0)[0] + 1
        starts.update(inc.tolist())
    return sorted(starts)
