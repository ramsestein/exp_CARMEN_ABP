# Desviaciones del protocolo

Ninguna por ahora. Cada desviación: fecha, sección del protocolo, cambio y motivo.

- 2026-12-05 · §6 y §9 · El entrenamiento pasa de "descargar todo y luego entrenar" a streaming (s11) con
  conjuntos fijos de evaluación (s10). Motivo: el volumen de MIMIC-III WDB y VitalDB hace inviable la descarga completa.
- 2026-12-05 · §6 y §7 · Al no haber partición de train descargada, B0 y M1–M3 se ajustan en validación
  (regresiones logísticas de 2–4 covariables, preespecificadas) y se evalúan en test.
- 2026-12-05 · §6 · La fase A usa VitalDB y MIMIC (antes solo MIMIC), alternando sujetos.
