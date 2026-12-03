"""Acceso a ventanas de señal preprocesada (ABP a 100 Hz, float16, NaN = no válido)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

_cache: dict[str, np.ndarray] = {}


def signal(root: Path, db: str, rec: str) -> np.ndarray:
    key = f"{db}/{rec}"
    if key not in _cache:
        _cache[key] = np.load(root / db / f"{rec}.npy", mmap_mode="r")
    return _cache[key]


def clean(w: np.ndarray) -> bool:
    return w.size > 0 and np.isfinite(w).all()


class EndingWindows(Dataset):
    """Ventanas de longitud `length_s` que TERMINAN en t_s (en segundos). Descarta las que tienen NaN."""

    def __init__(self, idx: pd.DataFrame, root: Path, length_s: int, fs: int = 100):
        self.root, self.n, self.fs = root, length_s * fs, fs
        keep = []
        for r in idx[["db", "rec", "t_s"]].itertuples(index=False):
            end = int(r.t_s * fs)
            if end - self.n >= 0 and clean(signal(root, r.db, r.rec)[end - self.n:end]):
                keep.append(r)
        self.rows = keep

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> torch.Tensor:
        r = self.rows[i]
        end = int(r.t_s * self.fs)
        return torch.from_numpy(np.asarray(signal(self.root, r.db, r.rec)[end - self.n:end], dtype=np.float32))


class RandomWindows(Dataset):
    """Ventanas aleatorias de `length_s` (continuación autosupervisada, sin etiquetas)."""

    def __init__(self, recs: pd.DataFrame, root: Path, length_s: int, n_samples: int, seed: int, fs: int = 100):
        self.root, self.n, self.N = root, length_s * fs, n_samples
        self.recs = recs[["db", "rec"]].drop_duplicates().to_records(index=False)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, i: int) -> torch.Tensor:
        for _ in range(50):
            db, rec = self.recs[self.rng.integers(len(self.recs))]
            x = signal(self.root, db, rec)
            if len(x) <= self.n:
                continue
            s = self.rng.integers(0, len(x) - self.n)
            w = np.asarray(x[s:s + self.n], dtype=np.float32)
            if clean(w):
                return torch.from_numpy(w)
        return torch.full((self.n,), 80.0)      # muy raro; ventana neutra para no romper el batch
