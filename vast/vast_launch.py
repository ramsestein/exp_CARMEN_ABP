"""Orquestador local del pipeline en Vast.ai.

Recorre las etapas en orden. Para cada una:
  1. Si el almacén ya tiene _DONE con el hash del config actual -> pasa su gate y sigue.
  2. Si no: busca la oferta más barata del perfil, crea la instancia, la etapa corre sola
     (vast/onstart.sh), y este script sondea el almacén hasta _DONE o _FAILED.
  3. Destruye la instancia (no se paga disco ocioso) y ejecuta el gate de salida.
  Si la instancia cae (exited/offline) o se pasa de tiempo, la destruye y relanza:
  las etapas reanudan desde su último checkpoint en el almacén.
La etapa 08 (Clínic) solo se lanza con --clinic y tras `python -m gates.lock create` + tag.

Requisitos en el ordenador que orquesta: `pip install vastai pyyaml`, rclone, y las variables
de entorno del README (VAST_API_KEY ya guardada con `vastai set api-key`, credenciales S3, GH_TOKEN).

    python -m vast.vast_launch                 # etapas 01-07
    python -m vast.vast_launch --from s04_heads
    python -m vast.vast_launch --clinic        # solo la 08, exige LOCK
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time

from common.store import is_done, load_config, remote, _rclone

STAGES = [  # (etapa, perfil, gate de salida)
    ("s01_download", "cpu", "G0"),
    ("s02_preprocess", "cpu", "G1"),
    ("s03_pretrain", "gpu", None),
    ("s04_heads", "gpu", "G2"),
    ("s05_features", "gpu", None),
    ("s06_comparators", "gpu", None),
    ("s07_analysis", "cpu", None),
]
CLINIC = ("s08_clinic", "gpu", None)

ENV_PASS = ["RCLONE_CONFIG_STORE_TYPE", "RCLONE_CONFIG_STORE_PROVIDER", "RCLONE_CONFIG_STORE_ACCESS_KEY_ID",
            "RCLONE_CONFIG_STORE_SECRET_ACCESS_KEY", "RCLONE_CONFIG_STORE_ENDPOINT", "RCLONE_CONFIG_STORE_REGION",
            "HF_TOKEN"]


def vast(*args: str) -> str:
    r = subprocess.run(["vastai", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"vastai {' '.join(args)}\n{r.stderr}")
    return r.stdout


def cheapest_offer(profile: dict) -> dict:
    offers = json.loads(vast("search", "offers", profile["query"], "-o", profile["order"], "--raw"))
    if not offers:
        raise RuntimeError(f"sin ofertas para: {profile['query']}")
    return offers[0]


def create_instance(cfg: dict, stage: str, profile: dict, git_ref: str) -> int:
    off = cheapest_offer(profile)
    repo = os.environ.get("REPO_URL", "https://github.com/ramsestein/exp_CARMEN_ABP")
    if os.environ.get("GH_TOKEN"):                       # repo privado
        repo = repo.replace("https://", f"https://x-access-token:{os.environ['GH_TOKEN']}@")
    env = {k: os.environ[k] for k in ENV_PASS if k in os.environ}
    env["RCLONE_LOG_DEST"] = remote(cfg, "logs")
    env_flags = " ".join(f"-e {k}={shlex.quote(v)}" for k, v in env.items())
    onstart = (f"git clone {repo} /workspace/repo && cd /workspace/repo && git checkout {git_ref} "
               f"&& bash vast/onstart.sh {stage}")
    out = vast("create", "instance", str(off["id"]), "--image", cfg["vast"]["image"],
               "--disk", str(profile["disk_gb"]), "--env", env_flags, "--onstart-cmd", onstart, "--raw")
    iid = json.loads(out)["new_contract"]
    print(f"[{stage}] instancia {iid} en {off.get('gpu_name')} a {off.get('dph_total', '?')} $/h")
    return int(iid)


def instance_status(iid: int) -> str:
    try:
        return json.loads(vast("show", "instance", str(iid), "--raw")).get("actual_status") or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def stage_failed(cfg: dict, stage: str) -> str | None:
    r = _rclone("cat", remote(cfg, stage, "_FAILED"), check=False)
    return r.stdout if r.returncode == 0 else None


def run_gate(gate: str | None) -> None:
    if gate:
        subprocess.run([sys.executable, "-m", "gates.check", gate], check=True)


def run_stage(cfg: dict, stage: str, prof_name: str, gate: str | None, git_ref: str, retries: int = 3) -> None:
    if is_done(cfg, stage):
        print(f"[{stage}] ya hecho")
        run_gate(gate)
        return
    profile = cfg["vast"]["profiles"][prof_name]
    for attempt in range(1, retries + 1):
        iid = create_instance(cfg, stage, profile, git_ref)
        t0, outcome = time.time(), None
        try:
            while True:
                time.sleep(cfg["vast"]["poll_s"])
                if is_done(cfg, stage):
                    outcome = "done"; break
                fail = stage_failed(cfg, stage)
                if fail:
                    outcome = "failed"; print(fail); break
                st = instance_status(iid)
                if st in ("exited", "offline", "unknown") and time.time() - t0 > 900:
                    outcome = "lost"; break
                if time.time() - t0 > cfg["vast"]["max_stage_hours"] * 3600:
                    outcome = "timeout"; break
                print(f"[{stage}] {st} · {int((time.time() - t0) / 60)} min")
        finally:
            vast("destroy", "instance", str(iid))
            print(f"[{stage}] instancia {iid} destruida ({outcome})")
        if outcome == "done":
            run_gate(gate)
            return
        if outcome == "failed":
            raise SystemExit(f"[{stage}] falló: revisa {remote(cfg, 'logs', stage + '.log')}")
        print(f"[{stage}] intento {attempt} perdido ({outcome}); se relanza y reanuda desde el checkpoint")
    raise SystemExit(f"[{stage}] agotados {retries} intentos")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--clinic", action="store_true")
    ap.add_argument("--git-ref", default=None, help="commit o tag a ejecutar (por defecto, HEAD local)")
    a = ap.parse_args()
    cfg = load_config()
    ref = a.git_ref or subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if a.clinic:
        run_stage(cfg, *CLINIC, git_ref=a.git_ref or "lock-v1")
        return
    names = [s for s, _, _ in STAGES]
    for st, prof, gate in STAGES[names.index(a.start) if a.start else 0:]:
        run_stage(cfg, st, prof, gate, ref)
    print("Etapas 01-07 completas. Revisa el informe interno y, si procede: python -m gates.lock create")


if __name__ == "__main__":
    main()
