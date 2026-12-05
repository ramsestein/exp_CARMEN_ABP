# Desviaciones del protocolo

Ninguna por ahora. Cada desviación: fecha, sección del protocolo, cambio y motivo.

- 2026-12-05 · §6 y §9 · El entrenamiento pasa de "descargar todo y luego entrenar" a streaming (s11) con
  conjuntos fijos de evaluación (s10). Motivo: el volumen de MIMIC-III WDB y VitalDB hace inviable la descarga completa.
- 2026-12-05 · §6 y §7 · Al no haber partición de train descargada, B0 y M1–M3 se ajustan en validación
  (regresiones logísticas de 2–4 covariables, preespecificadas) y se evalúan en test.
- 2026-12-05 · §6 · La fase A usa VitalDB y MIMIC (antes solo MIMIC), alternando sujetos.

- 2026-12-05 · §4 · Definición de evento D4, elegida con 20+12 sujetos de TRAIN (gates/diag_events.py; sin mirar
  validación ni test): caída sostenida = >= 80 % de los segundos válidos del minuto por debajo de T; PAM previa =
  >= T (antes T+5) en >= 90 % del tiempo VÁLIDO de los 10 min previos, con cobertura >= 50 %. La definición
  original daba 0–0,3 eventos/10 h (los huecos del SQI contaban como "no normal" y el margen +5 excluía basales
  normales con variabilidad); D4 da ~4/10 h en VitalDB y ~1/10 h en MIMIC. Ventanas estables: mediana >= T+5 y percentil 5 >= T (antes, mínimo >= T+5: el ruido latido a latido las eliminaba).
- 2026-12-05 · §3 · Test de MIMIC de 300 a 650 sujetos para alcanzar ~200 eventos primarios con D4.
