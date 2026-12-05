"""Gates automáticos G0–G2. El orquestador los ejecuta tras cada etapa; si fallan, se detiene.

    python -m gates.check G0|G1|G2
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from common.store import load_config, local, pull

MIN = {"G0_hours": 2000, "G1_test_events": 200, "G2_pit_max_dev": 0.05}


def g0(cfg):
    pull(cfg, "s01_download")
    c = pd.read_csv(local("s01_download", "G0_counts.csv"))
    print(c)
    assert set(c.db) >= {"vitaldb", "mimic3wdb"}, "faltan bases"
    assert c.hours.sum() >= MIN["G0_hours"], f"menos de {MIN['G0_hours']} h de ABP"


def g1(cfg):
    pull(cfg, "s10_eval_sets")
    c = pd.read_csv(local("s10_eval_sets", "G1_counts.csv"))
    print(c)
    T = cfg["events"]["primary_threshold"]
    ev = c[(c.split == "test") & (c["T"] == T)].events.sum()
    if ev < MIN["G1_test_events"]:
        print(f"AVISO G1: {ev} eventos primarios en test (< {MIN['G1_test_events']}): potencia limitada; "
              "se declara en el manuscrito. No bloquea.")
    assert (c[c["T"] == T].events > 0).all(), "algún conjunto de evaluación sin eventos primarios"


def g2(cfg):
    pull(cfg, "s11_train_stream")
    cal = json.load(open(local("s11_train_stream", "calibration.json")))
    print(json.dumps(cal, indent=2))
    dev = cal["stable"]["pit_max_dev"]
    assert dev <= MIN["G2_pit_max_dev"], (f"G2: cabeza estable mal calibrada (desviación PIT {dev:.3f}); "
                                         "no se interpreta la descomposición H/D")


if __name__ == "__main__":
    {"G0": g0, "G1": g1, "G2": g2}[sys.argv[1]](load_config())
    print(sys.argv[1], "superado")
