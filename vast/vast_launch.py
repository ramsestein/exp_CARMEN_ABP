"""Orquestador local del pipeline en Vast.ai.

Recorre las etapas en orden. Para cada una:
  1. Si el almacén ya tiene _DONE con el hash del config actual -> pasa su gate y sigue.
  2. Si no: busca la oferta más barata del perfil, crea la instancia, la etapa corre sola
     (vast/onstart.sh), y este script sondea el almacén hasta _DONE o _FAILED.
  3. Destruye la instancia (no se paga disco ocioso) y ejecuta el gate de salida.
  Si la instancia cae (exited/offline) o se pasa de tiempo, la destruye y relanza:
  las etapas reanudan desde su último checkpoint en el almacén.
La etapa 08 (Clínic) solo se lanza con --clinic y tras `python -m gates.lock create` + tag.

Requisitos en el ordenador que orquesta: `pip install vastai pyyaml pandas`, rclone y una vez
`bash vast/setup_drive.sh` (remoto 'store' con la app OAuth de OREO). La API key de Vast se lee de
~/.config/oreo/secretos.env; la definición del remoto 'store' se envía a la instancia.
GH_TOKEN solo si el repo es privado.

    python -m vast.vast_launch                 # s10 -> s11 -> s05 -> s06 -> s07
    python -m vast.vast_launch --from s11_train_stream
    python -m vast.vast_launch --clinic        # solo la 08, exige LOCK
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shlex
import subprocess
import sys
import time

from common.store import check_store, config_hash, is_done, load_config, remote, _rclone

STAGES = [  # (etapa, perfil, gate de salida)
    ("s10_eval_sets", "cpu", "G1"),
    ("s11_train_stream", "gpu", "G2"),
    ("s05_features", "gpu", None),
    ("s06_comparators", "gpu", None),
    ("s07_analysis", "cpu", None),
]
CLINIC = ("s08_clinic", "gpu", None)

ENV_PASS = ["HF_TOKEN"]
_VAST_KEY: str | None = None


import glob

SECRET_FILES = [os.path.expanduser("~/.config/oreo/secretos.env"),          # ubicaciones de OREO
                *sorted(glob.glob(os.path.expanduser("~/Proyectos/*oreo*/.env"))),
                os.path.join(os.path.dirname(__file__), "..", ".env")]
if os.environ.get("OREO_ENV"):                                             # ruta explícita, si la quieres fijar
    SECRET_FILES.insert(0, os.path.expanduser(os.environ["OREO_ENV"]))


def _read_env(path: str) -> dict[str, str]:
    """Mismo lector que OREO (herramientas/lanzar.py: secretos): `CLAVE=valor`, `export CLAVE=valor`,
    espacios, comillas y comentarios."""
    out = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        k, v = line.split("=", 1)
        v = v.strip()
        if not (v[:1] in "\"'" and v[-1:] == v[:1]):
            v = v.split(" #", 1)[0].strip()          # quita el comentario de fin de línea
        if v[:1] in "\"'" and v[-1:] == v[:1]:
            v = v[1:-1]                               # y después las comillas
        out[k.strip()] = v
    return out


def vast_key(cfg: dict) -> str:
    """API key de Vast, solo en memoria y nunca enviada a las instancias. Orden de búsqueda:
    variable VAST_API_KEY -> ~/.config/oreo/secretos.env (la de OREO) -> .env del repo."""
    global _VAST_KEY
    if _VAST_KEY is None:
        _VAST_KEY = os.environ.get("VAST_API_KEY", "")
        for f in SECRET_FILES:
            if _VAST_KEY or not os.path.exists(f):
                continue
            _VAST_KEY = _read_env(f).get("VAST_API_KEY", "")
        if not _VAST_KEY:
            raise SystemExit("Sin API key de Vast. Busqué en: " + ", ".join(SECRET_FILES) + ". Define OREO_ENV=<ruta del .env de OREO>.")
    return _VAST_KEY


def store_env(cfg: dict) -> dict[str, str]:
    """Exporta la definición del remoto 'store' (Drive, scope drive.file) como variables
    RCLONE_CONFIG_STORE_* para la instancia. Solo 'store'; 'secrets' no sale de tu ordenador."""
    name = cfg["store"]["rclone_remote"]
    dump = json.loads(subprocess.run(["rclone", "config", "dump"], capture_output=True, text=True,
                                     check=True).stdout)
    if name not in dump:
        raise SystemExit(f"Falta el remoto rclone '{name}': ejecuta vast/setup_drive.sh")
    if dump[name].get("scope") != "drive.file":
        raise SystemExit(f"El remoto '{name}' debe tener scope=drive.file para viajar a Vast.")
    return {f"RCLONE_CONFIG_{name.upper()}_{k.upper()}": str(v) for k, v in dump[name].items()}


def vast(*args: str) -> str:
    r = subprocess.run(["vastai", *args, "--api-key", vast_key(load_config())], capture_output=True, text=True)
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
    # el token OAuth es JSON (comillas, llaves): viaja en base64 y onstart.sh lo decodifica
    env["STORE_CFG_B64"] = base64.b64encode(json.dumps(store_env(cfg)).encode()).decode()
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


def heartbeat_ok(cfg: dict, stage: str) -> bool:
    r = _rclone("lsf", remote(cfg, "logs", f"{stage}.heartbeat"), check=False)
    return r.returncode == 0 and bool(r.stdout.strip())


def tail_logs(iid: int, n: int) -> str:
    """Últimas líneas del log de la instancia (salida de onstart.sh), en tu terminal."""
    try:
        out = vast("logs", str(iid), "--tail", str(n))
        return "\n".join("    | " + line for line in out.strip().splitlines()[-n:])
    except Exception as e:  # noqa: BLE001
        return f"    | (sin logs todavía: {str(e)[:120]})"


def stage_failed(cfg: dict, stage: str) -> str | None:
    """Solo cuenta un _FAILED de ESTA configuración (uno antiguo en Drive no debe abortar el relanzamiento)."""
    r = _rclone("cat", remote(cfg, stage, "_FAILED"), check=False)
    if r.returncode != 0:
        return None
    try:
        return r.stdout if json.loads(r.stdout).get("config_hash") == config_hash(cfg) else None
    except json.JSONDecodeError:
        return None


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
        # un _FAILED previo de esta misma configuración abortaría el nuevo intento al primer sondeo
        _rclone("deletefile", remote(cfg, stage, "_FAILED"), check=False)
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
                mins = int((time.time() - t0) / 60)
                if st in ("exited", "offline", "unknown") and mins > 15:
                    outcome = "lost"; break
                if time.time() - t0 > cfg["vast"]["max_stage_hours"] * 3600:
                    outcome = "timeout"; break
                # vigilancia: sin señal de vida en Drive a los 20 min, la instancia no está trabajando
                if mins >= 20 and not heartbeat_ok(cfg, stage):
                    print(f"[{stage}] sin heartbeat a los {mins} min: la instancia no arrancó bien")
                    print(tail_logs(iid, 60))
                    outcome = "no_heartbeat"; break
                print(f"[{stage}] {st} · {mins} min")
                print(tail_logs(iid, 6))
        finally:
            vast("destroy", "instance", str(iid))
            print(f"[{stage}] instancia {iid} destruida ({outcome})")
        if outcome == "done":
            run_gate(gate)
            return
        if outcome in ("failed", "no_heartbeat"):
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
    check_store(cfg)          # sin almacén legible, is_done daría "no hecho" y relanzaría etapas terminadas
    ref = a.git_ref or subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if a.clinic:
        run_stage(cfg, *CLINIC, git_ref=a.git_ref or "lock-v1")
        return
    names = [s for s, _, _ in STAGES]
    for st, prof, gate in STAGES[names.index(a.start) if a.start else 0:]:
        run_stage(cfg, st, prof, gate, ref)
    print("Etapas s10, s11, s05, s06 y s07 completas. Revisa el informe interno y, si procede: python -m gates.lock create")


if __name__ == "__main__":
    main()
