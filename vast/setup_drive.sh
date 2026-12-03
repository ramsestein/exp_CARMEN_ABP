#!/usr/bin/env bash
# Configuración única (en TU ordenador) de los dos remotos de Google Drive para rclone.
# Abre el navegador para autorizar con tu cuenta de Google; nada de esto viaja a Vast salvo
# el token del remoto "store" (scope drive.file).
#
# Recomendado: crea DOS clientes OAuth en Google Cloud Console (tipo "Desktop app"),
# uno para "store" y otro para "secrets". Con client_id distintos, drive.file aísla
# los ficheros de cada uno. Exporta antes de ejecutar:
#   STORE_CLIENT_ID, STORE_CLIENT_SECRET, SECRETS_CLIENT_ID, SECRETS_CLIENT_SECRET
set -euo pipefail

rclone config create store drive \
  client_id="${STORE_CLIENT_ID}" client_secret="${STORE_CLIENT_SECRET}" \
  scope=drive.file

rclone config create secrets drive \
  client_id="${SECRETS_CLIENT_ID}" client_secret="${SECRETS_CLIENT_SECRET}" \
  scope=drive.file

# Sube la API key de Vast UNA vez, por el remoto "secrets" (así queda dentro de su ámbito).
# Pega la key cuando la pida; no queda en el historial del shell.
read -rsp "API key de Vast: " VKEY; echo
printf '%s' "$VKEY" | rclone rcat "secrets:exp_CARMEN_ABP_secrets/vast_api_key.txt"
unset VKEY

rclone lsf store: >/dev/null && echo "store OK"
rclone cat "secrets:exp_CARMEN_ABP_secrets/vast_api_key.txt" >/dev/null && echo "secrets OK"
