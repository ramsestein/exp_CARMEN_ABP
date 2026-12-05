"""LOCK (G3): congela el protocolo antes de abrir el Clínic.

Uso local, tras revisar el informe interno de la etapa 07:
    python -m gates.lock create      # crea lock.json, lo sube al almacén e indica el tag a publicar
La etapa 08 llama a verify_lock(): exige que lock.json exista en el almacén, que el commit
actual sea el del tag y que los hashes de cabezas, LoRA y coeficientes coincidan.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys

from common.store import config_hash, load_config, local, pull, remote

FILES = [("s11_train_stream", "lora_best.pt"), ("s11_train_stream", "head_stable.pt"),
         ("s11_train_stream", "head_pre.pt"), ("s11_train_stream", "calibration.json"),
         ("s07_analysis", "models.joblib"), ("s07_analysis", "report.json")]


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def create(cfg: dict) -> None:
    for st in {s for s, _ in FILES}:
        pull(cfg, st)
    lock = {"config_hash": config_hash(cfg), "commit": _commit(), "tag": "lock-v1",
            "files": {f"{s}/{n}": sha(local(s, n)) for s, n in FILES if local(s, n).exists()}}
    p = local("lock", "lock.json")
    p.write_text(json.dumps(lock, indent=2))
    subprocess.run(["rclone", "copyto", str(p), remote(cfg, "lock", "lock.json")], check=True)
    print(json.dumps(lock, indent=2))
    print("\nAhora publica el tag:  git tag -a lock-v1 -m 'LOCK protocolo' && git push origin lock-v1")
    print("Y, si es posible, deposita protocolo + lock.json en OSF antes de lanzar la etapa 08.")


def verify_lock(cfg: dict) -> None:
    pull(cfg, "lock")
    p = local("lock", "lock.json")
    if not p.exists():
        raise SystemExit("G3: no hay lock.json en el almacén. La etapa 08 no puede correr.")
    lock = json.loads(p.read_text())
    tag_commit = subprocess.run(["git", "rev-list", "-n", "1", lock["tag"]], capture_output=True, text=True)
    if tag_commit.returncode != 0 or tag_commit.stdout.strip() != lock["commit"]:
        raise SystemExit(f'G3: el tag {lock["tag"]} no existe o no apunta al commit del LOCK.')
    if lock["config_hash"] != config_hash(cfg):
        raise SystemExit("G3: config.yaml ha cambiado desde el LOCK.")
    for key, h in lock["files"].items():
        s, n = key.split("/")
        if sha(local(s, n)) != h:
            raise SystemExit(f"G3: {key} no coincide con el LOCK.")
    print("G3 superado: protocolo congelado y verificado.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "create":
        create(load_config())
    else:
        verify_lock(load_config())
