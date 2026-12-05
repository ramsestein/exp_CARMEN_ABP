"""Fuentes de datos bajo demanda: listas de sujetos, partición determinista y descarga de UN registro.

Nada se descarga en bloque. La partición train/val/test se decide por hash del identificador de
sujeto (estable y sin necesidad de bajar datos), así que el entrenamiento en streaming nunca toca
sujetos de validación o test.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from functools import lru_cache

import numpy as np

from common.store import local

warnings.filterwarnings("ignore", category=FutureWarning, module="wfdb")   # aviso de pn_dir, inocuo


def split_of(db: str, subject: str, splits: dict) -> str:
    h = int(hashlib.sha256(f"{db}:{subject}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < splits["train"]:
        return "train"
    return "val" if h < splits["train"] + splits["val"] else "test"


@lru_cache(maxsize=None)
def subjects(db: str, cfg_json: str) -> tuple[str, ...]:
    """Lista de sujetos disponibles (cacheada en disco). VitalDB: casos con pista arterial.
    MIMIC-III WDB: directorios de sujeto del subconjunto 'matched' (abierto)."""
    cfg = json.loads(cfg_json)
    cache = local("sources", f"{db}_subjects.json")
    if cache.exists():
        return tuple(json.loads(cache.read_text()))
    if db == "vitaldb":
        import vitaldb
        out = [str(c) for c in vitaldb.find_cases([cfg["data"]["vitaldb"]["art_track"]])]
    else:
        import wfdb
        out = [s.strip("/") for s in wfdb.get_record_list(f'{cfg["data"]["mimic3wdb"]["pn_dir"]}/matched')]
    cache.write_text(json.dumps(out))
    return tuple(out)


def subjects_in(db: str, split: str, cfg: dict) -> list[str]:
    return [s for s in subjects(db, json.dumps(cfg, sort_keys=True)) if split_of(db, s, cfg["data"]["splits"]) == split]


def fetch(db: str, subject: str, cfg: dict, rng: np.random.Generator) -> dict | None:
    """Descarga UN registro: {'abp': array, 'fs': float, 'vaso': dict | None}. None si no hay ABP útil.
    MIMIC: se lee solo un tramo aleatorio de `max_hours_per_record` (lectura por rangos HTTP),
    no el registro entero."""
    if db == "vitaldb":
        import vitaldb
        d = cfg["data"]["vitaldb"]
        art = vitaldb.load_case(int(subject), [d["art_track"]], 1 / 500)
        if art is None or len(art) == 0:
            return None
        vaso = vitaldb.load_case(int(subject), d["vaso_tracks"], 1)
        return {"abp": art[:, 0].astype(np.float32), "fs": 500.0,
                "vaso": {k: vaso[:, i] for i, k in enumerate(d["vaso_tracks"])} if vaso is not None else None}

    import wfdb
    d = cfg["data"]["mimic3wdb"]
    base = f'{d["pn_dir"]}/matched/{subject}'
    # solo registros MAESTROS de forma de onda (p000020-2183-04-28-17-47), no sus segmentos (3109339_0060)
    # ni los de numéricas (...n): una cabecera por registro en vez de decenas
    names = wfdb.get_record_list(base)
    masters = [x for x in names if x.startswith("p") and not x.endswith("n")]
    if not masters:                    # respaldo: cualquier registro que no sea segmento, layout ni numéricas
        masters = [x for x in names if "_" not in x and not x.endswith("n")]
    for r in masters:
        h = wfdb.rdheader(r, pn_dir=base)
        sig_names = list(h.sig_name or [])
        # registro multisegmento: la lista de señales está en el segmento *_layout, no en la maestra
        for seg in getattr(h, "seg_name", None) or []:
            if seg.endswith("_layout"):
                sig_names = list(wfdb.rdheader(seg, pn_dir=base).sig_name or [])
                break
        if d["signal_name"] not in sig_names:
            continue
        span = int(d["max_hours_per_record"] * 3600 * h.fs)
        start = int(rng.integers(0, max(1, h.sig_len - span)))
        rec = wfdb.rdrecord(r, pn_dir=base, channel_names=[d["signal_name"]], m2s=True,
                            sampfrom=start, sampto=min(h.sig_len, start + span))
        if rec.p_signal is None or not np.isfinite(rec.p_signal).any():
            continue
        return {"abp": rec.p_signal[:, 0].astype(np.float32), "fs": float(rec.fs), "vaso": None, "rec": r}
    return None
