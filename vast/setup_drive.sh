#!/usr/bin/env bash
# Configuración única (en TU ordenador) del remoto de Drive para este proyecto.
#
# Reutiliza la aplicación OAuth de Google de OREO (el client_id/secret del remoto 'gdrive' de
# oreo_generador_exp), así que el navegador se abre con esa misma app y solo hay que pulsar "Permitir".
# Diferencia con OREO: aquí el remoto 'store' usa scope drive.file (solo ve lo que crea este rclone),
# porque su token viaja a máquinas de Vast que no controlas.
set -euo pipefail

command -v rclone >/dev/null || { echo "Instala rclone: sudo apt install rclone"; exit 1; }

read -r CID CSEC < <(rclone config dump | python3 -c '
import json, sys
c = json.load(sys.stdin).get("gdrive")
if not c:
    sys.exit("No existe el remoto gdrive de OREO: configúralo antes (rclone config, tipo drive).")
if not c.get("client_id"):
    sys.exit("El remoto gdrive no tiene client_id propio; añádelo antes (README de oreo_generador_exp).")
print(c["client_id"], c["client_secret"])')

if rclone listremotes | grep -qx "store:"; then
  echo "El remoto 'store' ya existe; lo dejo como está."
else
  echo "Se abrirá el navegador con la app de Google de OREO: acepta con tu cuenta."
  rclone config create store drive client_id="$CID" client_secret="$CSEC" scope=drive.file >/dev/null   # no imprimir el token
fi

rclone mkdir store:exp_CARMEN_ABP/runs
rclone lsf store:exp_CARMEN_ABP >/dev/null && echo "store OK -> Drive:exp_CARMEN_ABP/runs"

# API key de Vast: se reutiliza la de OREO (~/.config/oreo/secretos.env, VAST_API_KEY=...).
F=$(grep -l '^VAST_API_KEY=' "$HOME/.config/oreo/secretos.env" $HOME/Proyectos/*oreo*/.env 2>/dev/null | head -1 || true)
if [ -n "$F" ]; then echo "API key de Vast: encontrada en $F"
else echo "AVISO: no encuentro VAST_API_KEY; define OREO_ENV=<ruta del .env de OREO>"; fi
