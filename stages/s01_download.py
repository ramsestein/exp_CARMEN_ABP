"""Etapa 01 — descarga de VitalDB y MIMIC-III WDB (acceso abierto), en paralelo y reanudable.

- VitalDB y MIMIC se descargan a la vez, cada uno con su pool de hilos.
- Cada `progress_min` minutos se sube a Drive lo descargado + progress.json + inventario parcial,
  para ver el avance y para que una instancia nueva reanude sin repetir lo ya bajado.
El Clínic NO se descarga aquí: solo en la etapa 08, después del LOCK.
Salida: ABP nativa por registro en NPZ + inventario (G0).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import threading
import time

import numpy as np
import pandas as pd

from common.store import local, pull, push, run_stage

STAGE = "s01_download"
PROGRESS_MIN = 10
_lock = threading.Lock()
_rows: list[dict] = []
_state = {"vitaldb_done": 0, "vitaldb_total": 0, "mimic_kept": 0, "mimic_scanned": 0, "mimic_target": 0}


def _add(row: dict) -> None:
    with _lock:
        _rows.append(row)


# ------------------------------------------------------------------ VitalDB
def _vitaldb(cfg: dict) -> None:
    import vitaldb
    d = cfg["data"]["vitaldb"]
    cases = vitaldb.find_cases([d["art_track"]])
    if d["max_cases"]:
        cases = cases[: d["max_cases"]]
    _state["vitaldb_total"] = len(cases)
    out = local(STAGE, "vitaldb")
    out.mkdir(parents=True, exist_ok=True)

    def one(cid: int) -> None:
        f = out / f"{cid}.npz"
        try:
            if not f.exists():
                art = vitaldb.load_case(cid, [d["art_track"]], 1 / 500)[:, 0]
                vaso = vitaldb.load_case(cid, d["vaso_tracks"], 1)
                np.savez_compressed(f, abp=art.astype(np.float32), fs=500.0,
                                    vaso=vaso.astype(np.float32), vaso_names=np.array(d["vaso_tracks"]))
            n = np.load(f)["abp"].shape[0]
            _add({"db": "vitaldb", "rec": str(cid), "subject": str(cid), "file": str(f), "ok": True,
                  "hours": n / 500 / 3600})
        except Exception as e:  # noqa: BLE001
            _add({"db": "vitaldb", "rec": str(cid), "ok": False, "err": repr(e)})
        finally:
            with _lock:
                _state["vitaldb_done"] += 1

    with cf.ThreadPoolExecutor(24) as ex:
        list(ex.map(one, cases))


# ------------------------------------------------------------------ MIMIC-III WDB
def _mimic(cfg: dict) -> None:
    import wfdb
    d = cfg["data"]["mimic3wdb"]
    base = f'{d["pn_dir"]}/matched'
    out = local(STAGE, "mimic3wdb")
    out.mkdir(parents=True, exist_ok=True)
    subjects = wfdb.get_record_list(base)
    np.random.default_rng(cfg["seed"]).shuffle(subjects)
    _state["mimic_target"] = d["max_records"]
    stop = threading.Event()

    def one(subj_dir: str) -> None:
        if stop.is_set():
            return
        sid = subj_dir.strip("/").split("/")[-1]
        done = list(out.glob(f"{sid}*.npz"))                     # reanudación: ya bajado
        try:
            if done:
                z = np.load(done[0])
                _add({"db": "mimic3wdb", "rec": done[0].stem, "subject": sid, "file": str(done[0]),
                      "ok": True, "hours": z["abp"].shape[0] / float(z["fs"]) / 3600})
                with _lock:
                    _state["mimic_kept"] += 1
                return
            for r in [x for x in wfdb.get_record_list(f"{base}/{subj_dir}") if not x.endswith("n")]:
                h = wfdb.rdheader(r, pn_dir=f"{base}/{subj_dir}")
                if d["signal_name"] not in (h.sig_name or []):
                    continue
                maxlen = int(d["max_hours_per_record"] * 3600 * h.fs)
                rec = wfdb.rdrecord(r, pn_dir=f"{base}/{subj_dir}", channel_names=[d["signal_name"]],
                                    sampto=min(h.sig_len, maxlen))
                f = out / f"{r}.npz"
                np.savez_compressed(f, abp=rec.p_signal[:, 0].astype(np.float32), fs=float(rec.fs))
                _add({"db": "mimic3wdb", "rec": r, "subject": sid, "file": str(f), "ok": True,
                      "hours": rec.sig_len / rec.fs / 3600})
                with _lock:
                    _state["mimic_kept"] += 1
                    if _state["mimic_kept"] >= d["max_records"]:
                        stop.set()
                break                                            # un registro por sujeto (diversidad)
        except Exception as e:  # noqa: BLE001
            _add({"db": "mimic3wdb", "rec": sid, "ok": False, "err": repr(e)})
        finally:
            with _lock:
                _state["mimic_scanned"] += 1

    with cf.ThreadPoolExecutor(32) as ex:
        list(ex.map(one, subjects))


# ------------------------------------------------------------------ progreso
def _snapshot(cfg: dict, final: bool = False) -> None:
    with _lock:
        inv = pd.DataFrame(list(_rows))
        st = dict(_state, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), final=final)
    if len(inv):
        inv.to_parquet(local(STAGE, "inventory.parquet"))
        ok = inv[inv.ok] if "ok" in inv else inv
        st["hours_by_db"] = ok.groupby("db")["hours"].sum().round(1).to_dict() if "hours" in ok else {}
    local(STAGE, "progress.json").write_text(json.dumps(st, indent=2))
    print("[progreso]", json.dumps(st))
    push(cfg, STAGE)


def main(cfg: dict) -> None:
    pull(cfg, STAGE)                                             # reanuda lo subido por una instancia anterior
    workers = [threading.Thread(target=_vitaldb, args=(cfg,)), threading.Thread(target=_mimic, args=(cfg,))]
    for w in workers:
        w.start()
    last = time.time()
    while any(w.is_alive() for w in workers):
        time.sleep(15)
        if time.time() - last > PROGRESS_MIN * 60:
            _snapshot(cfg)
            last = time.time()
    _snapshot(cfg, final=True)
    inv = pd.read_parquet(local(STAGE, "inventory.parquet"))
    summary = inv[inv.ok].groupby("db").agg(records=("rec", "count"), hours=("hours", "sum"))
    summary.to_csv(local(STAGE, "G0_counts.csv"))
    print(summary)


if __name__ == "__main__":
    run_stage(STAGE, main)
