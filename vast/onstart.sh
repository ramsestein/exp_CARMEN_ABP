#!/usr/bin/env bash
# Arranque de cada instancia de Vast: prepara el entorno y ejecuta UNA etapa.
# Uso (lo invoca vast_launch.py vía --onstart-cmd):  bash vast/onstart.sh <etapa>
set -euo pipefail
STAGE="$1"
cd /workspace/repo
export ABP_LOCAL=/workspace/abp
mkdir -p "$ABP_LOCAL"
exec > >(tee -a "/workspace/${STAGE}.log") 2>&1

# --- etapa 00: entorno (idempotente) ---
if ! command -v rclone >/dev/null; then
  apt-get update -qq && apt-get install -y -qq rclone wget git >/dev/null
fi
pip install -q -r requirements.txt
if [ ! -d /workspace/CARMEN ]; then
  git clone --depth 1 https://github.com/dlcjfgmlnasa/CARMEN /workspace/CARMEN
  pip install -q -e "/workspace/CARMEN[hf]"
  mkdir -p /workspace/CARMEN/checkpoints
  huggingface-cli download dlcjfgmlnasa28/CARMEN carmen-base.pt --local-dir /workspace/CARMEN/checkpoints
fi
# CARMEN busca checkpoints/<nombre>.pt relativo al cwd: enlace simbólico
ln -sfn /workspace/CARMEN/checkpoints /workspace/repo/checkpoints
sha256sum /workspace/CARMEN/checkpoints/carmen-base.pt | tee "/workspace/carmen_sha256.txt"

# --- etapa pedida ---
python -m "stages.${STAGE}"

# Sube el log y queda en espera: el orquestador detecta _DONE/_FAILED y destruye la instancia.
rclone copyto "/workspace/${STAGE}.log" "${RCLONE_LOG_DEST}/${STAGE}.log" || true
sleep infinity
