# data/surtido_motor/ — Impulso (Surtido Ideal)

**Qué colocar (obligatorio):** la carpeta `outputs/Surtido Ideal - Medición/` completa de tu carpeta de trabajo anterior
(`df_matches.csv`, `df_sin_pareja.csv`, `estado_matching.json` y los demás CSV). Ahí están los pares congelados de G01-G03 y el estado del G04.

**No la borres ni la reemplaces a mano.** El motor la actualiza solo cuando un cierre se **carga**; las pruebas (`dry_run`) la dejan como estaba.
Respáldala antes de cada `cargar`, sobre todo antes del cierre de diciembre (el G04 pasa a definitivo y cambia sus pares).

Las ventas, cosechas, territorio, segmentación y lista de bodega vienen de BigQuery.

## Penalización de Inka Chips — `data_codis.xlsx` (única entrada manual)

Coloca aquí `data_codis.xlsx` en formato largo con las columnas `ciudad`, `periodo` (mes) y `toneladas` (volumen de las codis; Callao se suma a Lima).
Debe traer 2025 y 2026 hasta el mes de cierre; si falta el mes de cierre, ese mes no se penaliza y la corrida avisa. Actualízalo antes de cada cierre.
La ciudad de cada DEX está en `config/dex_ciudad.yaml` (si una DEX con venta de Inka no está, el cálculo se detiene y la lista).
El resultado queda en `base_penalizacion_inkachips` (y la vista `vw_base_ton_atribuibles_penalizado_vigente`); `valor_atribuible` no se modifica.
