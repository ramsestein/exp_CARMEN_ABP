# exp_CARMEN_ABP

Sorpresa predictiva (NLL) de un modelo generativo de la onda de presión arterial invasiva como precursor
de hipotensión. CARMEN-base + LoRA + cabeza categórica; entrenamiento con VitalDB y MIMIC-III Waveform
Database; validación externa en Barcelona SICU Signals (Hospital Clínic). Todo el cómputo corre en Vast.ai.

El protocolo completo (hipótesis, eventos, análisis, LOCK) está en el documento del proyecto.
Este repositorio lo implementa tal cual: **cualquier desviación del protocolo se documenta en `DEVIATIONS.md`**.

## Estructura

```
config.yaml            # única fuente de parámetros; su hash marca cada etapa
common/                # almacén y marcadores, señal (SQI, PAM, eventos, ventanas), modelo, análisis
stages/s01..s08        # una etapa = un script idempotente (python -m stages.sXX)
gates/check.py         # G0 (datos), G1 (recuentos), G2 (calibración)
gates/lock.py          # G3: LOCK antes del Clínic (tag + hashes)
vast/vast_launch.py    # orquestador local: alquila, lanza, sondea, destruye, reanuda
vast/onstart.sh        # arranque de cada instancia (entorno + CARMEN + una etapa)
```

**El entrenamiento no descarga los datos en bloque** (MIMIC-III WDB y VitalDB son decenas de TB): va en streaming.

| Etapa | Qué hace | Dónde | Gate |
| --- | --- | --- | --- |
| s10_eval_sets | Descarga UNA vez los conjuntos fijos de validación y test (150/300 sujetos por base), partición por hash del sujeto | CPU | G1 |
| s11_train_stream | Dos hilos: uno descarga sujetos de train al azar (VitalDB y MIMIC alternos) y los preprocesa en memoria; el otro entrena en GPU con el lote anterior. Fase A (LoRA) y fase BC (cabezas), cada una con early stopping, que también para la descarga | GPU | G2 |
| s05_features | NLL, H, D, LR por bloque y por instante (val y test) | GPU | — |
| s06_comparators | C1 Chronos-T5 zero-shot · C2 MSE de CARMEN original | GPU | — |
| s07_analysis | B0, M1–M3, C1–C2 ajustados en val, evaluados en test | CPU | — |
| LOCK | `python -m gates.lock create` + `git tag lock-v1` (+ OSF) | local | G3 |
| s08_clinic | Barcelona SICU: preprocesado congelado, inferencia, recall y alarmas/h | GPU | — |

### Primero en tu ordenador (sin Vast ni Drive)

```bash
bash run_local.sh smoke     # 4+4 sujetos por base, minutos; log en directo en tu terminal
```

Solo cuando la prueba local pase entera se lanza en Vast. El lanzador muestra el log de la instancia
en tu terminal y la destruye si a los 20 min no ha escrito su heartbeat en Drive.

## Puesta en marcha (ordenador que orquesta)

El almacén es **Google Drive** (tu cuenta) vía rclone, reutilizando lo que ya tienes de OREO:

- **Remoto `store`:** misma app OAuth de Google que el remoto `gdrive` de OREO (su client_id), pero con
  scope `drive.file`: su token viaja a las instancias de Vast y solo ve lo que crea este rclone.
  Artefactos y checkpoints en `exp_CARMEN_ABP/runs/<etapa>/`.
- **API key de Vast:** la de OREO, en `~/.config/oreo/secretos.env` (`VAST_API_KEY=...`). Solo se lee en tu
  ordenador; nunca se envía a las instancias.

```bash
git clone https://github.com/ramsestein/exp_CARMEN_ABP && cd exp_CARMEN_ABP
python3 -m venv .venv && source .venv/bin/activate && pip install vastai pyyaml pandas
bash vast/setup_drive.sh                  # abre el navegador con la app de OREO: "Permitir"
export ABP_LOCAL=$HOME/abp_local          # caché local para los gates
git push                                  # la instancia clona el commit que lanzas
python -m vast.vast_launch                # etapas 01-07, con gates
```

Límites de Google Drive a tener en cuenta: unos 750 GB de subida al día por cuenta (s01 sube del orden
de 100–150 GB de señal nativa) y cuota de espacio de tu plan (prevé 300–500 GB entre todas las etapas).

Tras revisar `s07_analysis/report.json`:

```bash
python -m gates.lock create
git tag -a lock-v1 -m "LOCK protocolo" && git push origin lock-v1
python -m vast.vast_launch --clinic                # etapa 08, verifica el LOCK antes de leer el Clínic
```

## Verificaciones previas obligatorias (semana 1)

1. **Pistas de VitalDB:** `vitaldb.find_cases(['SNUADC/ART'])` y nombres exactos de las perfusiones de
   vasopresor (`Orchestra/...`) en `config.yaml`.
2. **Pista arterial del Clínic:** nombre completo de `BP_WAV` dentro de los .vital (puede llevar prefijo de dispositivo).
3. **CARMEN:** que `carmen-base.pt` trae `next_head` (bloque K del checkpoint; el código por defecto usa
   K = 4, el artículo describe K = 24) y que `out["patches"]` está normalizado con media/DE de la ventana
   (afecta a C2 y a la pérdida de la fase A).
4. **MIMIC-III WDB:** volumen real de registros con ABP para fijar `max_records`.
5. **vastai:** sintaxis de `--env` y del campo de estado con `vastai create instance --help` /
   `vastai show instance --help` (la documentación pública no detalla todos los flags).
6. **Coste:** recalcular con los recuentos de G0/G1 antes de lanzar las etapas GPU.

## Limitaciones conocidas del código

- La PAM es una media móvil de 2 s sobre la onda; con ritmos muy regulares puede tener un sesgo de fase de
  1–3 mmHg (visto en la prueba sintética). Alternativa en evaluación: media por latido.
- La cabeza es factorizada por muestra: la NLL es una pseudo-verosimilitud.
- El análisis negativo por tipo de artefacto solo cuenta motivos de SQI; falta cruzar la NLL por bloque
  con el motivo (unir `s05_features/blocks` con `s02_preprocess/sqi.parquet`).

## Licencias

Código: licencia pendiente de decidir. CARMEN: PolyForm Noncommercial 1.0.0 (pesos derivados, mismo régimen).
Datos: VitalDB y MIMIC-III WDB (PhysioNet, acceso abierto); Barcelona SICU Signals (CC BY 4.0). Cita obligatoria.
