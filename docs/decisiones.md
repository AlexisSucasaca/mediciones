# Decisiones y reglas técnicas acordadas (octubre 2026)

## Publicación: lo reportado no cambia
- **Línea base:** lo reportado de setiembre 2026 se sembró en `mediciones` como el cierre `2026-09-01` (versión 1, `config_hash = 'reportado'`).
  CPB 774.0 t, CPM 1,316.3 t, surtido 307.8 t, Champion 328.8 t.
- **Frontera** (`src/mediciones/frontera.py`): cada cierre publica solo lo posterior al último mes publicado por cierres anteriores. Lo cerrado
  se recalcula únicamente para medir la deriva y nunca se publica. Un cierre anterior al último publicado se bloquea; repetir un cierre ya
  publicado no carga nada (salvo `reproceso`).
- **Lo vigente** (vistas `vw_*_vigente` = `frontera.vigente_local`): última versión de cada (programa, cierre) y, por (programa, mes, cosecha),
  el cierre más reciente que lo publicó.
- **Provisional por cosecha:** solo el G04 de Impulso (cosecha `2026-12-01`) se republica completo en cada cierre entre `provisional_desde`
  (`2026-10-01`) y `provisional_hasta` (`2027-02-01`). Sus pares no se verifican contra lo publicado mientras es provisional.
- **Estado local** (`estado_local.py`): pares fijos de CPB/CPM y la carpeta `outputs/` de surtido y Champion se respaldan antes de correr y
  se restauran al terminar, salvo carga real. Un `dry_run`, una carga bloqueada o un error no dejan rastro.

## Deriva (validación en cada cierre)
- Por celda mes × categoría (× cosecha en brechas): bloquea con ≥ 0.25 pp en brechas o ≥ 1 % y ≥ 1 kg en toneladas
  (`incremental.TOLERANCIA_CELDA`). Las altas tardías (llaves que no estaban publicadas) no cuentan. Los conteos por fila son informativos.
- Validación de setiembre (motor contra reportado, por mes × categoría): CPB y Champion exactos; CPM 99.2 % (máx. 0.08 pp); surtido dentro
  de 0.22 pp y +0.10 % en el total, con residuo por ventas corregidas de unos 22 controles.

## Impulso (surtido)
- **Calendario** (`calendario.py`, `programas.yaml`): G01 feb-abr (cosecha abr), G02 may-jun (jun), G03 jul-set (ago), G04 oct-dic (dic).
  Retroactivo: los meses previos a la cosecha de quien entró antes toman la brecha de los meses 0-2 de su cosecha.
- **G04 en dos etapas:** preliminar en oct-nov (anclado en octubre, incremental; en las salidas se rotula con la cosecha diciembre) y
  definitivo desde diciembre (se descartan los pares preliminares y se empareja completo con cosecha diciembre; se congela).
- **G03:** cerró altas en setiembre. Su julio retroactivo completa la referencia con octubre, pero queda como se reportó (frontera).
- **Controles congelados** conservan su serie aunque hoy los saque un filtro de la base: territorio de impulso (`terr_impulso`, 19 controles
  salieron después del reporte), compañía excluida o lista de bodega (`surtido_ideal_bodeg`, la lista creció hacia atrás).
- **Consultas ancladas al cierre:** segmentación vigente al cierre (no la última que exista) y marca ROMA con tope al cierre.

## Champion
- Cosecha ancla con altas acumulativas; sus funciones idénticas a surtido (tamaño de muestra, hojas Excel) se comparten.
- **Lista de clientes mensual:** el motor usa el archivo cuyo nombre trae el mes del cierre (aunque haya otros y aunque el nombre tenga un error de tipeo) y acepta la columna
  `cod_cliente_dex` o `Cliente DEX Cod`. Las altas que solo vienen en la lista entran en el mes de cierre, **salvo que ya tengan entrada publicada** (el primer mes publicado del
  cliente, que el runner le pasa como `ENTRADAS_PUBLICADAS`) o congelada: reasignarlas al mes de cierre les quitaría sus meses anteriores (falló en octubre con 11 clientes).
- **Conciliación mensual** (informativa): altas, bajas, cambios de código y clientes sin segmento contra la lista del mes anterior; un cambio de código no cuenta como alta ni baja.
- **Segmento:** sale de `Base Minimayorista vf.xlsx` (`Premium/Plus/Alto/Base`). `segmentos_manual.csv` completa solo a quienes la base no trae. El segmento de la lista de clientes
  (`Oro +/Oro/Plata`) es otra clasificación, sin equivalencia 1 a 1, y no se usa.
- Cambios de código: `equivalencias_codigos.csv` (acumulativo; cadenas al código más antiguo). El archivo legacy toma la versión más reciente.

## CPB y CPM
- **Atipana -> Dora (dic-2026):** ATIPANA DEX (cod_cliente 1000001534, sucursal 243) pasó a DORA DISTRIBUCIONES (1000059582, sucursal 317) desde nov-2026; los clientes finales conservaron su
  `cod_cliente_dex`. Es **una sola DEX** en todo el historial: `1000059582` se agrega a `CLIENTES_CONTROL` (CPB 15, CPM 17) para que la sucursal 317 entre al universo, y ambas sucursales
  comparten la etiqueta de DEX `DISTRIBUIDORA DORA (LIMA)` (estrato `nom_compania`). No se reescribe lo ya publicado; aplica a los cierres desde noviembre 2026. **Surtido y Champion:** la DEX sale del nombre (`nom_compania`), así que `ATIPANA DEX S.A.C.` (y `DORA DISTRIBUCIONES S.A.C.`) se unifican a `DISTRIBUIDORA DORA (LIMA)` (el `nom_sucursal` vigente, el mismo de CPB y CPM) en la consulta (Surtido: cosecha y sell-out; Champion: sell-out). En Surtido, Dora
  también entra a `dex_oficina` (CM-LIMA / NS CHICO) y a la lista `dex` de DEX sin surtido, igual que Atipana. Los pares congelados no se tocan (van por código de cliente).
- Cada mes se empareja por separado: un cierre calcula solo el mes nuevo (`RECALCULAR_DESDE`); `validar_cerrados=True` recalcula los cerrados.
- Pares de meses cerrados: se restauran desde `base_espejos` publicada.

## UB atribuible
- Los 4 programas usan el método de CPB/CPM (`metodo_ub: notebook`): con año anterior, atribuible × (UB base / toneladas año anterior); sin año
  anterior, **atribuible** × UB/TN de referencia de la categoría y mes. CPB/CPM filtran el negocio CP1 (su perímetro de ventas); surtido y
  Champion no filtran (su sell-out tampoco).
- Corrección del 2026-10-25: en cosechas, la UB de los clientes sin año anterior se calculaba sobre las toneladas actuales, y los
  `reactivado` (0 t atribuibles) recibían UB. Corregido. La UB de setiembre de surtido y Champion se republicó como versión 3: surtido
  S/ 1,265,712, Champion S/ 2,054,716. Guarda: si hay UB atribuible con 0 toneladas atribuibles, no se carga.
- Lavavajillas JW (CPM): UB 0 en 2026, limitación conocida.

## BigQuery
- `sql/ddl_mediciones.sql` crea tablas y vistas. `bigquery.actualizar_esquema(cli, ejecutar=True)` las deja al día.
- **Tablas de una versión anterior:** si quedaran columnas obligatorias que el motor no carga, `bigquery.recrear_tablas_vacias(cli, confirmar=True)`
  (solo si están vacías). La siembra y el runner revisan las 3 tablas antes de cargar la primera: nunca queda una carga a medias.


## Penalización de Inka Chips (surtido)
- Solo surtido, escenario B: se descuenta del incremental de Inka el crecimiento natural del mercado (codis 2026 vs 2025) de la ciudad de cada DEX. `valor_atribuible` no se toca.
- Tabla aparte `base_penalizacion_inkachips` (+ vistas `vw_base_penalizacion_inkachips_vigente` y `vw_base_ton_atribuibles_penalizado_vigente`): la tasa cambia en cada cierre, así que cada cierre republica la tabla completa (todos los meses de Inka hasta el cierre) y la vista toma el último cierre. Por eso NO va en `base_ton_atribuibles`, cuyos meses cerrados quedan fijos (frontera).
- t por ciudad = promedio mensual de (codis 2026 − codis 2025) en los meses con dato en ambos años, enero..cierre, piso 0. Peso DEX = Inka DEX / codis de la ciudad en el mes (0 si codis no vendió; tope 100 % en la ciudad). Reparto al cliente por su participación en `toneladas_actual`. El neto puede ser negativo a nivel cliente.
- Atipana y Dora son una sola DEX (Lima). Un fallo del cálculo no bloquea la carga principal: queda como alerta.
- Antes del primer `cargar`: ejecutar la sección 8 de `sql/ddl_mediciones.sql` y completar `config/dex_ciudad.yaml`.


## Tipos de cliente en CPB y CPM (pedido de Clau, dic-2026) — `estrato_base_cero`
- **Alcance:** solo CPB y CPM (familia mensual). Surtido y Champion no cambian. Interruptor por programa en `config/programas.yaml` (`estrato_base_cero`); apagado, el motor produce exactamente lo de antes.
- **Tipos** (pre = mismo mes del año anterior = `serie[t-12]`): recurrente (pre>0, post>0) · abandonador (pre>0, post=0) · recuperado (pre=0, post>0, ya existía) · nuevo (pre=0, post>0, creado después de ese mes: `fec_creacion > periodo_ant`, misma regla de `atribucion.py`). Fecha desconocida = recuperado. `fec_creacion` sale de `cr_cliente_dex` (fecha mínima por cliente; si la consulta falla se avisa y todo base cero cuenta como recuperado).
- **Control abierto en los mismos grupos (opción A):** cada lado se clasifica por su propia compra.
- **Pares:** recurrentes + abandonadores = brecha integral de los pares, exacto (descomposición aditiva del DiD por par). Se reporta como aporte en pp sobre la base total de acción (`brecha_pct`) y sobre la base propia del grupo (`brecha_pct_propia`). La brecha de abandonadores es **retención** (la acción pierde menos que el control), no volumen adicional. La de recurrentes es condicionada al resultado del mes.
- **Estrato base cero (nuevos y recuperados):** sin pre no hay DiD ni pares. Contrafactual = media del volumen del control base cero del mismo estrato (tipo × banda de historia × oficina × DEX × segmento; banda de historia = meses EXACTOS con compra en la ventana (0..11) × mitad del volumen histórico), con cascada si el estrato tiene < 5 controles: se suelta primero la geografía y **nunca la historia**. Sin control de su misma historia, el cliente de acción queda **sin soporte común** (no se compara; `pct_sin_soporte`). IC por bootstrap bayesiano (pesos Exp(1)) de ambos lados; piso `N_MIN_PARES` (30) clientes de acción con control para reportar. No hay tendencias paralelas: se reporta el balance (SMD) de la historia previa (`smd_historia`, `balance_ok`, umbral 0.25) y `pct_sin_soporte`. **El SMD solo no basta**: en una simulación sin efecto, bandas gruesas (0 / 1-2 / 3+ meses) daban brecha +12 % con IC que excluía el cero y SMD 0.12-0.19 (< 0.25); con meses exactos y sin bajar de la banda de historia queda ~0 (tests `test_estrato_no_inventa_brecha...`). `reportable` del estrato = n suficiente Y balance_ok (`apto_atribucion`); sin eso su banda no se usa para atribuir (NaN, no se imputa).
- **Sesgo conocido (conservador):** la población es la del pool (activos: historia en la ventana o compra actual). Los activos sin historia que no compran ahora no están, así que en la banda de historial 0 la brecha mide el tamaño de la compra, no la incidencia.
- **Atribuible de los nuevos/recuperados (decisión del 2026-12-07):** deja de ser el 100 %. Misma lógica de los antiguos: el crecimiento (infinito frente a base 0) se acota a la banda IC80 de la brecha de su estrato (fracción atribuible = brecha / volumen actual de acción del tipo) → recibe el **techo** de la banda, con piso en 0. Sin banda: NaN (no se imputa, `flg_sin_banda_ic`). Con `estrato_base_cero`, la normalización usa `regla_estado='programa'` (no pisa el atribuible con el volumen); `ub.py` toma `valor_atribuible` para los nuevos; `validacion.py` exige 0 ≤ atribuible ≤ volumen.
- **Efecto en lo publicado:** cambia el `valor_atribuible` de los nuevos de los meses ya cargados. Recargarlos es un `reproceso` con `validar_cerrados=True` y `aceptar_deriva` con motivo; los meses cerrados no se recalculan en un cierre normal, así que encender el interruptor sin reprocesar deja la serie con dos criterios.
- **Salidas:** `df_brechas_grupo` (una fila por celda × grupo; `ambito` = pares | base_cero; `integral` solo de pares) → `ResultadoFamilia.grupo`, `runs/<corrida>/<programa>_grupos.parquet` y la hoja `Brechas_por_grupo` de la `vista_previa`. Columna `tipo_cliente` en `df_base_completa`. **Pendiente (fase 2):** tabla `base_brechas_grupo` en BigQuery (DDL, vista vigente, carga y frontera) y la hoja en `exportar`.
- **Qué NO es:** el "integral 100 % de clientes" en un solo número con IC no existe todavía: pares y base cero tienen bases distintas (la de los pares es una muestra emparejada; la de base cero es la población). Se reporta por grupo y el atribuible total por grupo sale de `valor_atribuible` agrupado por `tipo_cliente`.


### Integral de los 4 grupos (`ambito='integral_4g'`)
La brecha integral del 100 % de clientes = recurrentes + abandonadores (pares) + nuevos + recuperados (base cero). Se reporta como **% sobre la base de acción de los pares** (volumen del año anterior; misma base que la brecha de pares), con `aporte_pp_<grupo>` que suman la integral. Nuevos y recuperados no tienen base: aportan al numerador, no al denominador (infla el % cuando pesan mucho, p. ej. Cereales). El IC80/90/95 combina las distancias del punto a cada extremo de pares y de cada grupo base cero con raíz de suma de cuadrados (poblaciones disjuntas, bootstraps independientes): **aproximación normal, no bootstrap conjunto**. Solo suman los grupos base cero `apto_atribucion`; si falta alguno, `integral_completa=False` y `reportable=False` (no se imputa). Las filas `ambito='pares'`, `grupo='integral'` siguen siendo la integral solo de pares.


### Champion: estrato base cero para nuevos y reactivados (`champion_motor.estrato_base_cero`)
Mismo estimador que CPB/CPM (`tipos_mensual.brechas_base_cero_cosechas`), por categoría x mes calendario (una sola cosecha ancla). Acción = clientes de acción con `peso_ant == 0` ese mes; control = clientes no tratados con base 0 en t-12; ambos con historia en t-12..t-1 o compra actual. Tipo: `nuevo` si `fec_creacion > t-12` (misma regla `no_existia_periodo_pasado` de Champion), el resto `recuperado` (= `reactivado`; fecha desconocida = recuperado). El atribuible de nuevos y reactivados con compra pasa a ser el techo de la banda IC80/90/95 de su estrato (piso 0); sin banda (n insuficiente o historia desbalanceada) = NaN en `ton_atrib_*` y 0 en `valor_atribuible`. Antes: nuevos = 100 % de su volumen y reactivados = 0 (su `toneladas_ant` es 0). Con el flag apagado el script produce lo mismo que antes. No se parte recurrentes/abandonadores en Champion (solo nuevos y reactivados). Sale una hoja `Brechas_por_grupo` con las brechas del estrato. **No validado con datos reales** (sin acceso a BigQuery): revisar `balance_ok`, `pct_sin_soporte`, `apto_atribucion` en el dry_run antes de publicar.
