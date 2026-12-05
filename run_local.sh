#!/usr/bin/env bash
# Ejecuta el pipeline en TU ordenador, sin Vast ni Drive, viendo el log en directo.
#   bash run_local.sh smoke     # prueba de punta a punta en minutos (pocos sujetos)
#   bash run_local.sh full      # ejecución completa en local (si la GPU da)
# Requiere: CARMEN instalado (pip install -e ".[hf]" de su repo) y checkpoints/carmen-base.pt aquí.
set -euo pipefail
MODE="${1:-smoke}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ABP_NO_STORE=1 ABP_LOCAL="${ABP_LOCAL:-$HOME/abp_local}"
[ "$MODE" = "smoke" ] && export ABP_SMOKE=1
for st in s10_eval_sets s11_train_stream s05_features s06_comparators s07_analysis; do
  echo "================ $st ($MODE) ================"
  python -m "stages.$st"
done
echo "Hecho. Resultados en $ABP_LOCAL$( [ "$MODE" = smoke ] && echo /smoke )"
