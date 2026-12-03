"""Etapa 02 — remuestreo a 100 Hz, SQI, PAM, eventos, ventanas y particiones por sujeto.

Salida:
  signals/<db>/<rec>.npy      ABP a 100 Hz (float16), NaN en bloques no válidos
  index.parquet               una fila por instante de predicción (todas las T)
  sqi.parquet                 SQI por bloque de 6 s con motivo (análisis de artefactos)
  G1_counts.csv               eventos y ventanas por base, partición y umbral
Este mismo código (congelado) se reutiliza en la etapa 08.
"""
from __future__ import annotations

import concurrent.futures as cf

import numpy as np
import pandas as pd

from common import signal as S
from common.store import load_config, local, pull, run_stage

STAGE = "s02_preprocess"


def process_record(row: dict, cfg: dict, out_root, vaso: bool) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    s = cfg["signal"]
    z = np.load(row["file"], allow_pickle=True)
    x = S.resample(z["abp"].astype(float), float(z["fs"]), s["fs_target"])
    fs = s["fs_target"]
    sqi = S.block_sqi(x, fs, s["block_s"], s["sqi"])
    n = int(s["block_s"] * fs)
    valid = np.repeat(sqi.valid.to_numpy(), n)
    valid = np.concatenate([valid, np.zeros(len(x) - len(valid), bool)])
    x_clean = x.copy()
    x_clean[~valid] = np.nan
    m = S.map_series(x_clean, fs, cfg["events"]["map_smooth_s"])

    vstarts = None
    if vaso and "vaso" in z.files:
        rates = {str(k): z["vaso"][:, i] for i, k in enumerate(z["vaso_names"])}
        vstarts = S.vaso_starts_from_rates(rates)

    frames = []
    for T in [cfg["events"]["primary_threshold"], *cfg["events"]["sensitivity_thresholds"]]:
        on = S.detect_onsets(m, T, cfg["events"])
        sp = S.event_spans(m, T, on)
        idx = S.prediction_index(m, on, sp, T, cfg, vstarts)
        idx["T"] = T
        idx["n_onsets"] = len(on)
        if vaso and vstarts is not None and T == cfg["events"]["primary_threshold"]:
            # evento compuesto (análisis secundario 3): caída o inicio/aumento de vasopresor
            comp = sorted(set(on) | set(vstarts))
            for h in cfg["events"]["horizons_min"]:
                ca = np.array(comp)
                idx[f"y_comp_h{h}"] = [int(((ca > t) & (ca <= t + h * 60)).any()) for t in idx.t_s]
        frames.append(idx)
    idx = pd.concat(frames, ignore_index=True)
    for k in ("db", "rec", "subject"):
        idx[k] = row[k]
        sqi[k] = row[k]

    f = out_root / row["db"] / f'{row["rec"]}.npy'
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, x_clean.astype(np.float16))
    return idx, sqi


def assign_splits(idx: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"])
    sp = cfg["data"]["splits"]
    out = []
    for db, g in idx.groupby("db"):
        subs = g.subject.unique()
        rng.shuffle(subs)
        a = int(len(subs) * sp["train"])
        b = a + int(len(subs) * sp["val"])
        lab = {s: "train" for s in subs[:a]} | {s: "val" for s in subs[a:b]} | {s: "test" for s in subs[b:]}
        out.append(g.assign(split=g.subject.map(lab)))
    return pd.concat(out, ignore_index=True)


def run_records(inv: pd.DataFrame, cfg: dict, out_root, vaso_dbs=("vitaldb",)):
    idxs, sqis = [], []
    with cf.ProcessPoolExecutor() as ex:
        futs = [ex.submit(process_record, r, cfg, out_root, r["db"] in vaso_dbs)
                for r in inv.to_dict("records")]
        for f in cf.as_completed(futs):
            try:
                res = f.result()
            except Exception as e:  # noqa: BLE001
                print("registro descartado:", repr(e))
                continue
            if res:
                idxs.append(res[0])
                sqis.append(res[1])
    return pd.concat(idxs, ignore_index=True), pd.concat(sqis, ignore_index=True)


def main(cfg: dict) -> None:
    src = pull(cfg, "s01_download")
    inv = pd.read_parquet(src / "inventory.parquet")
    inv = inv[inv.ok].copy()
    inv["file"] = inv["file"].str.replace(r"^.*/s01_download/", str(src) + "/", regex=True)
    idx, sqi = run_records(inv, cfg, local(STAGE, "signals"))
    idx = assign_splits(idx, cfg)
    idx.to_parquet(local(STAGE, "index.parquet"))
    sqi.to_parquet(local(STAGE, "sqi.parquet"))
    g1 = (idx[idx.eligible].groupby(["db", "split", "T"])
          .agg(subjects=("subject", "nunique"), instants=("t_s", "size"),
               events=("n_onsets", lambda v: v.groupby(idx.loc[v.index, "rec"]).first().sum()),
               stable=("win_type", lambda v: (v == "stable").sum()),
               pre_event=("win_type", lambda v: (v == "pre_event").sum())))
    g1.to_csv(local(STAGE, "G1_counts.csv"))
    print(g1)


if __name__ == "__main__":
    run_stage(STAGE, main)
