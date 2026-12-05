#!/usr/bin/env bash
# Arranque de cada instancia de Vast: prepara el entorno y ejecuta UNA etapa.
# Uso (lo invoca vast_launch.py vía --onstart-cmd):  bash vast/onstart.sh <etapa>
set -euo pipefail
STAGE="$1"
cd /workspace/repo
export ABP_LOCAL=/workspace/abp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$ABP_LOCAL"
exec > >(tee -a "/workspace/${STAGE}.log") 2>&1

# Remoto 'store' (Google Drive, scope drive.file) recibido en base64 desde vast_launch.py
eval "$(python3 -c 'import base64,json,os,shlex
for k,v in json.loads(base64.b64decode(os.environ["STORE_CFG_B64"])).items():
    print(f"export {k}={shlex.quote(v)}")')"
unset STORE_CFG_B64

# --- etapa 00: entorno (idempotente) ---
if ! command -v rclone >/dev/null; then
  apt-get update -qq && apt-get install -y -qq rclone wget git >/dev/null
fi
pip install -q -r requirements.txt
if [ ! -d /workspace/CARMEN ]; then
  git clone --depth 1 https://github.com/dlcjfgmlnasa/CARMEN /workspace/CARMEN
  pip install -q -e "/workspace/CARMEN[hf]"
  mkdir -p /workspace/CARMEN/checkpoints
  (hf download dlcjfgmlnasa28/CARMEN carmen-base.pt --local-dir /workspace/CARMEN/checkpoints \
    || huggingface-cli download dlcjfgmlnasa28/CARMEN carmen-base.pt --local-dir /workspace/CARMEN/checkpoints)
fi
# CARMEN busca checkpoints/<nombre>.pt relativo al cwd: enlace simbólico
ln -sfn /workspace/CARMEN/checkpoints /workspace/repo/checkpoints
sha256sum /workspace/CARMEN/checkpoints/carmen-base.pt | tee "/workspace/carmen_sha256.txt"

# --- señal de vida en Drive: confirma que rclone funciona desde la instancia ---
echo "$(date -u +%FT%TZ) instancia lista, empieza ${STAGE}" | rclone rcat "${RCLONE_LOG_DEST}/${STAGE}.heartbeat" \
  || echo "!! rclone NO puede escribir en Drive desde la instancia"

# log a Drive cada 5 min mientras corre la etapa
( while true; do sleep 300; rclone copyto "/workspace/${STAGE}.log" "${RCLONE_LOG_DEST}/${STAGE}.log" >/dev/null 2>&1; done ) &

# --- etapa pedida (sin abortar el script si falla, para que el log llegue siempre a Drive) ---
set +e
python -m "stages.${STAGE}"
CODE=$?
echo "== fin de ${STAGE} con código ${CODE}"
rclone copyto "/workspace/${STAGE}.log" "${RCLONE_LOG_DEST}/${STAGE}.log" || true
sleep infinity
