"""Etapa 01 — descarga de VitalDB y MIMIC-III WDB (acceso abierto).

El Clínic NO se descarga aquí: solo en la etapa 08, después del LOCK.
Salida: ABP nativa por registro en NPZ + inventario (G0).
"""
from __future__ import annotations

import concurrent.futures as cf

import numpy as np
import pandas as pd

from common.store import local, run_stage

STAGE = "s01_download"


def _vitaldb(cfg: dict) -> pd.DataFrame:
    import vitaldb
    d = cfg["data"]["vitaldb"]
    cases = vitaldb.find_cases([d["art_track"]])
    if d["max_cases"]:
        cases = cases[: d["max_cases"]]
    out = local(STAGE, "vitaldb")
    out.mkdir(parents=True, exist_ok=True)

    def one(cid: int) -> dict:
        f = out / f"{cid}.npz"
        if f.exists():
            return {"db": "vitaldb", "rec": str(cid), "subject": str(cid), "file": str(f), "ok": True}
        try:
            art = vitaldb.load_case(cid, [d["art_track"]], 1 / 500)[:, 0]
            vaso = vitaldb.load_case(cid, d["vaso_tracks"], 1)         # 1 Hz
            np.savez_compressed(f, abp=art.astype(np.float32), fs=500.0,
                                vaso=vaso.astype(np.float32), vaso_names=np.array(d["vaso_tracks"]))
            return {"db": "vitaldb", "rec": str(cid), "subject": str(cid), "file": str(f),
                    "ok": True, "hours": len(art) / 500 / 3600}
        except Exception as e:  # noqa: BLE001
            return {"db": "vitaldb", "rec": str(cid), "ok": False, "err": repr(e)}

    with cf.ThreadPoolExecutor(16) as ex:
        rows = list(ex.map(one, cases))
    return pd.DataFrame(rows)


def _mimic(cfg: dict) -> pd.DataFrame:
    import wfdb
    d = cfg["data"]["mimic3wdb"]
    out = local(STAGE, "mimic3wdb")
    out.mkdir(parents=True, exist_ok=True)
    # Lista de registros del subconjunto 'matched' (abierto): directorios pXX/pXXXXXX/
    recs = wfdb.get_record_list(f'{d["pn_dir"]}/matched')
    rng = np.random.default_rng(cfg["seed"])
    rng.shuffle(recs)

    rows, kept = [], 0
    for subj_dir in recs:
        if kept >= d["max_records"]:
            break
        try:
            sub = wfdb.get_record_list(f'{d["pn_dir"]}/matched/{subj_dir}')
        except Exception:  # noqa: BLE001
            continue
        for r in [x for x in sub if not x.endswith("n")]:        # 'n' = numerics
            try:
                h = wfdb.rdheader(r, pn_dir=f'{d["pn_dir"]}/matched/{subj_dir}')
                if d["signal_name"] not in (h.sig_name or []):
                    continue
                maxlen = int(d["max_hours_per_record"] * 3600 * h.fs)
                rec = wfdb.rdrecord(r, pn_dir=f'{d["pn_dir"]}/matched/{subj_dir}',
                                    channel_names=[d["signal_name"]], sampto=min(h.sig_len, maxlen))
                f = out / f"{r}.npz"
                np.savez_compressed(f, abp=rec.p_signal[:, 0].astype(np.float32), fs=float(rec.fs))
                rows.append({"db": "mimic3wdb", "rec": r, "subject": subj_dir.strip("/").split("/")[-1],
                             "file": str(f), "ok": True, "hours": rec.sig_len / rec.fs / 3600})
                kept += 1
                break                                            # un registro por sujeto (diversidad)
            except Exception as e:  # noqa: BLE001
                rows.append({"db": "mimic3wdb", "rec": r, "ok": False, "err": repr(e)})
    return pd.DataFrame(rows)


def main(cfg: dict) -> None:
    inv = pd.concat([_vitaldb(cfg), _mimic(cfg)], ignore_index=True)
    inv.to_parquet(local(STAGE, "inventory.parquet"))
    summary = inv[inv.ok].groupby("db").agg(records=("rec", "count"), hours=("hours", "sum"))
    summary.to_csv(local(STAGE, "G0_counts.csv"))
    print(summary)


if __name__ == "__main__":
    run_stage(STAGE, main)
