"""Almacenamiento externo y marcadores de etapa.

Cada etapa escribe sus artefactos en store:<bucket>/<prefix>/<etapa>/ y, al terminar,
un fichero _DONE con el hash del config. Una etapa cuyo _DONE coincide con el hash
actual no se vuelve a ejecutar (idempotencia), lo que permite reanudar en otra
instancia si Vast interrumpe la actual.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LOCAL = Path(os.environ.get("ABP_LOCAL", "/workspace/abp"))   # disco local (instancia u ordenador propio)
if os.environ.get("ABP_SMOKE") == "1":
    LOCAL = LOCAL / "smoke"                                   # la prueba no pisa los datos reales


NO_STORE = os.environ.get("ABP_NO_STORE") == "1"      # modo local: sin Drive, todo en ABP_LOCAL

SMOKE = {   # ABP_SMOKE=1: prueba de punta a punta en minutos (también en tu GPU local)
    "eval_sets": {"vitaldb": {"val": 12, "test": 12}, "mimic3wdb": {"val": 6, "test": 6}},
    "stream": {"download_workers": 4, "eval_download_workers": 4, "prefetch_records": 8, "random_per_record": 16, "shard_windows": 64,
               "eval_every_shards": 1, "val_windows": 64, "max_hours": 0.5},
    "train": {"pretrain": {"batch_size": 2, "accum_steps": 2, "patience_evals": 1},
              "head": {"batch_size": 4, "patience_evals": 1}},
    "analysis": {"bootstrap": 50},
}


def _merge(a: dict, b: dict) -> dict:
    for k, v in b.items():
        a[k] = _merge(a.get(k, {}), v) if isinstance(v, dict) else v
    return a


def load_config(path: Path | str = ROOT / "config.yaml") -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if os.environ.get("ABP_SMOKE") == "1":
        cfg = _merge(cfg, SMOKE)
        cfg["store"]["bucket_prefix"] = "smoke"           # no mezcla resultados de prueba con los reales
    return cfg


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def remote(cfg: dict, stage: str, *parts: str) -> str:
    s = cfg["store"]
    path = "/".join([s["bucket"], s["bucket_prefix"], stage, *parts])
    return f'{s["rclone_remote"]}:{path}'


def local(stage: str, *parts: str) -> Path:
    p = LOCAL.joinpath(stage, *parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _rclone(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    if NO_STORE:                                         # modo local: no hay almacén externo
        return subprocess.CompletedProcess(args, 3, "", "ABP_NO_STORE")
    r = subprocess.run(["rclone", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        # que el log diga POR QUÉ falla rclone (auth, cuota, ruta...)
        raise RuntimeError(f"rclone {' '.join(args[:3])} -> código {r.returncode}\n{r.stderr[-2000:]}")
    return r


def is_done(cfg: dict, stage: str) -> bool:
    if NO_STORE:
        f = LOCAL / stage / "_DONE"
        return f.exists() and json.loads(f.read_text()).get("config_hash") == config_hash(cfg)
    r = _rclone("cat", remote(cfg, stage, "_DONE"), check=False)
    if r.returncode != 0:
        if "not found" in (r.stderr or "").lower():
            return False
        # cualquier otro error (token caducado, red) NO significa "no hecho": relanzaría una etapa ya terminada
        raise RuntimeError(f"no puedo leer el almacén ({stage}/_DONE):\n{(r.stderr or '').strip()[-600:]}")
    try:
        return json.loads(r.stdout).get("config_hash") == config_hash(cfg)
    except json.JSONDecodeError:
        return False


def mark(cfg: dict, stage: str, status: str = "DONE", **extra) -> None:
    payload = {"config_hash": config_hash(cfg), "status": status,
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}
    tmp = local(stage, f"_{status}")
    tmp.write_text(json.dumps(payload, indent=2))
    if NO_STORE:
        return
    _rclone("copyto", str(tmp), remote(cfg, stage, f"_{status}"))


def push(cfg: dict, stage: str) -> None:
    """Sube todo el directorio local de la etapa al almacenamiento externo."""
    if NO_STORE:
        return
    _rclone("copy", str(LOCAL / stage), remote(cfg, stage), "--transfers", "4", "--tpslimit", "8", "--drive-chunk-size", "128M")


def pull(cfg: dict, stage: str) -> Path:
    """Baja los artefactos de una etapa previa (entrada de la actual)."""
    dst = LOCAL / stage
    dst.mkdir(parents=True, exist_ok=True)
    r = _rclone("copy", remote(cfg, stage), str(dst), "--transfers", "4", "--tpslimit", "8",
                "--drive-chunk-size", "128M", check=False)
    if r.returncode not in (0, 3):           # 3 = el directorio aún no existe en Drive (primera ejecución)
        raise RuntimeError(f"rclone pull {stage} -> código {r.returncode}\n{r.stderr[-2000:]}")
    return dst


def run_stage(stage: str, fn) -> None:
    """Envoltorio común: salta si ya está hecho, marca FAILED si revienta."""
    cfg = load_config()
    if is_done(cfg, stage):
        print(f"[{stage}] ya hecho con este config; nada que hacer")
        return
    try:
        fn(cfg)
        push(cfg, stage)
        mark(cfg, stage, "DONE")
        print(f"[{stage}] DONE")
    except Exception as e:  # noqa: BLE001
        try:
            push(cfg, stage)              # guarda lo avanzado para reanudar
        except Exception:  # noqa: BLE001
            pass
        mark(cfg, stage, "FAILED", error=repr(e))
        raise


def check_store(cfg: dict) -> None:
    """Comprobación previa: el remoto responde con un token válido."""
    if NO_STORE:
        return
    r = _rclone("lsd", f"{cfg['store']['rclone_remote']}:", check=False)
    if r.returncode != 0:
        err = (r.stderr or "").strip()
        hint = ("\n→ token caducado o revocado: ejecuta  rclone config reconnect "
                f"{cfg['store']['rclone_remote']}:  y vuelve a lanzar") if ("invalid_grant" in err or "token" in err) else ""
        raise SystemExit(f"El almacén '{cfg['store']['rclone_remote']}:' no responde:\n{err[-600:]}{hint}")
