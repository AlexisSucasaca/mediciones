"""
Penalización del atribuible de Inka Chips (solo surtido, escenario B: crecimiento 2026 vs 2025 del mercado).

`valor_atribuible` (incremental YoY de Inka) NO se toca. Aquí se calcula, en una tabla aparte, cuánto de ese incremental
se explica por el crecimiento natural del mercado de la ciudad (data de las codis) y el neto resultante.

Método (por cierre; la tasa cambia cada mes porque cambia el cierre):
  1. crecimiento natural t de cada ciudad = max(0, promedio mensual de (codis 2026 - codis 2025)) sobre los meses
     con dato en AMBOS años, de enero al mes de cierre.
  2. peso de una DEX en un mes = toneladas de Inka de la DEX / toneladas de codis de la ciudad ese mes
     (0 si codis no vendió ese mes; el peso total de la ciudad se topa en 100 %).
  3. a_quitar de la DEX-mes = t x peso. Se reparte entre los clientes de la DEX por su participación en
     `toneladas_actual` de ese mes, es decir: a_quitar_cliente = t x ton_cliente / ton_codis_ciudad.
  4. neto = valor_atribuible - a_quitar (puede quedar negativo a nivel cliente).
La penalización de una ciudad-mes nunca supera el crecimiento del mercado (t).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .esquema import COLS_PEN, T_PEN  # noqa: F401

PROGRAMA_PENALIZADO = 'surtido_motor'
CLAVE_PEN = ['cod_cliente', 'des_categoria', 'periodo']

# nombres aceptados en el Excel de las codis (se normalizan a ciudad / periodo / toneladas)
_ALIAS = {'ciudad': ['ciudad', 'provincia', 'city', 'zona', 'region', 'región'],
          'periodo': ['periodo', 'período', 'mes', 'fecha'],
          'toneladas': ['toneladas', 'volumen (tn)', 'volumen (ton)', 'ton', 'tn', 'volumen', 'volumen_ton', 'peso_ton', 'peso']}


def _canon(s):
    import unicodedata
    t = unicodedata.normalize('NFKD', str(s).strip().upper())
    return ''.join(c for c in t if not unicodedata.combining(c))


def cargar_mapa_dex_ciudad(ruta_yaml):
    """{DEX (nom_compania) -> ciudad}, en mayúsculas. Lima incluye Callao (se resuelve en el Excel con `ciudades_equivalentes`)."""
    cfg = yaml.safe_load(Path(ruta_yaml).read_text(encoding='utf-8'))
    mapa = {_canon(k): _canon(v) for k, v in cfg['dex_ciudad'].items()}
    equiv = {_canon(k): _canon(v) for k, v in (cfg.get('ciudades_equivalentes') or {}).items()}
    return mapa, equiv


def leer_codis(ruta, equivalentes=None):
    """
    Lee data_codis.xlsx (única entrada manual) en formato largo: ciudad, periodo, toneladas. Suma si hay varias filas por ciudad-mes.
    `equivalentes`: {ciudad del Excel -> ciudad de trabajo} (p. ej. CALLAO -> LIMA).
    """
    df = pd.read_excel(ruta)
    cols = {c: str(c).strip().lower() for c in df.columns}
    ren = {}
    for destino, alias in _ALIAS.items():
        origen = next((c for c, n in cols.items() if n in alias), None)
        if origen is None:
            raise ValueError(f'{ruta}: falta la columna de {destino} (acepto {alias}); trae {list(df.columns)}')
        ren[origen] = destino
    d = df.rename(columns=ren)[['ciudad', 'periodo', 'toneladas']].copy()
    d['ciudad'] = d['ciudad'].map(_canon).replace(equivalentes or {})
    per = d['periodo']
    if pd.api.types.is_numeric_dtype(per):          # 202601
        per = per.astype(int).astype(str)
        d['periodo'] = pd.to_datetime(per, format='%Y%m')
    else:
        d['periodo'] = pd.to_datetime(per)
    d['periodo'] = d['periodo'].dt.to_period('M').dt.to_timestamp()
    d['toneladas'] = pd.to_numeric(d['toneladas'], errors='coerce')
    return d.groupby(['ciudad', 'periodo'], as_index=False)['toneladas'].sum()


def crecimiento_por_ciudad(codis, cierre):
    """
    Crecimiento natural t (toneladas/mes) por ciudad, escenario B: promedio de (mes 2026 - mismo mes 2025) sobre los meses de enero
    al cierre con dato en ambos años, con piso en 0. Devuelve DataFrame [ciudad, crecimiento_ton, n_meses].
    """
    cierre = pd.Timestamp(cierre)
    anio = cierre.year
    c = codis.copy()
    c['mes'] = c['periodo'].dt.month
    a, b = c[c['periodo'].dt.year == anio], c[c['periodo'].dt.year == anio - 1]
    m = a.merge(b, on=['ciudad', 'mes'], suffixes=('_act', '_ant'))
    m = m[(m['periodo_act'] <= cierre) & m['toneladas_act'].notna() & m['toneladas_ant'].notna()]
    m['delta'] = m['toneladas_act'] - m['toneladas_ant']
    g = m.groupby('ciudad').agg(crecimiento_ton=('delta', 'mean'), n_meses=('delta', 'size')).reset_index()
    g['crecimiento_ton'] = g['crecimiento_ton'].clip(lower=0)
    return g


def calcular_penalizacion(ton, codis, cierre, mapa_dex_ciudad):
    """
    ton: filas de Inka Chips de base_ton_atribuibles (vigente + lo nuevo del cierre) con cod_cliente, cod_cliente_dex, nom_compania, des_categoria,
         periodo, toneladas_actual, valor_atribuible. codis: salida de leer_codis. Devuelve el detalle cliente x categoría x mes (sin columnas técnicas).
    Lanza ValueError si hay una DEX con venta de Inka sin ciudad asignada (no se adivina).
    """
    cierre = pd.Timestamp(cierre)
    d = ton.copy()
    d['periodo'] = pd.to_datetime(d['periodo'])
    d = d[d['periodo'] <= cierre].copy()
    d['ciudad'] = d['nom_compania'].map(_canon).map(mapa_dex_ciudad)
    sin = sorted(d.loc[d['ciudad'].isna(), 'nom_compania'].dropna().unique())
    if sin:
        raise ValueError(f'DEX con venta de Inka Chips sin ciudad en config/dex_ciudad.yaml: {sin}')
    d['toneladas_actual'] = pd.to_numeric(d['toneladas_actual'], errors='coerce').fillna(0.0)
    d['valor_atribuible'] = pd.to_numeric(d['valor_atribuible'], errors='coerce').fillna(0.0)

    t = crecimiento_por_ciudad(codis, cierre).set_index('ciudad')['crecimiento_ton']
    cod = codis.rename(columns={'toneladas': 'ton_codis_ciudad'})
    d = d.merge(cod, on=['ciudad', 'periodo'], how='left')
    d['crecimiento_ciudad_ton'] = d['ciudad'].map(t).fillna(0.0)

    # peso de la DEX en la ciudad-mes; si la suma de DEX supera 100 % se reescala para que la penalización no pase del crecimiento del mercado
    dex_mes = d.groupby(['ciudad', 'periodo', 'nom_compania'])['toneladas_actual'].transform('sum')
    ciu_mes = d.groupby(['ciudad', 'periodo'])['toneladas_actual'].transform('sum')
    venta_cod = d['ton_codis_ciudad'].where(d['ton_codis_ciudad'] > 0)
    tope = (venta_cod / ciu_mes.where(ciu_mes > 0)).clip(upper=1.0)            # <1 solo cuando Inka > codis
    d['peso_dex'] = (dex_mes / venta_cod * tope.fillna(1.0)).fillna(0.0)
    share = (d['toneladas_actual'] / dex_mes.where(dex_mes > 0)).fillna(0.0)    # participación del cliente en su DEX-mes
    d['ton_a_quitar'] = d['crecimiento_ciudad_ton'] * d['peso_dex'] * share
    d['valor_atribuible_penalizado'] = d['valor_atribuible'] - d['ton_a_quitar']
    d['ton_codis_ciudad'] = d['ton_codis_ciudad'].fillna(0.0)
    return d


def avisos(codis, cierre):
    """Mensajes para el usuario: el Excel de codis no llega al mes de cierre."""
    cierre = pd.Timestamp(cierre)
    out = []
    ult = codis['periodo'].max()
    if ult < cierre:
        out.append(f'data_codis llega hasta {ult:%Y-%m}, el cierre es {cierre:%Y-%m}: los meses sin dato de codis no se penalizan (peso 0)')
    return out


ESTADO_INKA = 'cien_pct_atribuible_sin_control'      # flg_estado_yoy de las filas de Inka Chips (diferencial YoY, sin matching)
RUTA_CODIS = Path('data') / 'surtido_motor' / 'data_codis.xlsx'
RUTA_MAPA = Path('config') / 'dex_ciudad.yaml'


def filas_inka(ton):
    return ton[ton['flg_estado_yoy'] == ESTADO_INKA].copy()


def armar_para_carga(ton_publicado, ton_nuevo, raiz, cierre, programa=PROGRAMA_PENALIZADO):
    """
    Penalización de TODOS los meses de Inka hasta el cierre: lo ya publicado (vigente) + lo que este cierre publica (gana el nuevo si repite llave).
    Devuelve (DataFrame con COLS_PEN sin columnas técnicas, lista de avisos). DataFrame vacío si no hay insumo o no hay filas de Inka.
    """
    raiz = Path(raiz)
    ruta = raiz / RUTA_CODIS
    if not ruta.exists():
        return pd.DataFrame(), [f'penalización de Inka Chips omitida: falta {RUTA_CODIS} (única entrada manual)']
    mapa, equiv = cargar_mapa_dex_ciudad(raiz / RUTA_MAPA)
    partes = [x for x in (ton_publicado, ton_nuevo) if x is not None and len(x)]
    if not partes:
        return pd.DataFrame(), []
    ton = pd.concat([filas_inka(x) for x in partes], ignore_index=True)
    if ton.empty:
        return pd.DataFrame(), ['penalización de Inka Chips: no hay filas de Inka Chips']
    ton['periodo'] = pd.to_datetime(ton['periodo'])
    ton = ton.drop_duplicates(CLAVE_PEN, keep='last')
    codis = leer_codis(ruta, equiv)
    det = calcular_penalizacion(ton, codis, cierre, mapa)
    det['programa'] = programa
    det['periodo'] = det['periodo'].dt.date
    return det[[c for c in COLS_PEN if c in det.columns]], avisos(codis, cierre)


def unir_a_ton(ton, pen):
    """
    Agrega a las toneladas por cliente-categoría-mes `ton_a_quitar` y `valor_atribuible_penalizado` (= valor_atribuible - ton_a_quitar).
    Las filas sin penalización (no Inka, o meses sin penalizar) quedan con ton_a_quitar = 0, es decir penalizado = valor_atribuible.
    """
    t = ton.copy()
    cols = ['cod_cliente', 'des_categoria', 'periodo']
    if pen is None or len(pen) == 0:
        t['ton_a_quitar'] = 0.0
    else:
        p = pen[cols + ['ton_a_quitar']].copy()
        p['periodo'] = pd.to_datetime(p['periodo'])
        t['_per'] = pd.to_datetime(t['periodo'])
        t = t.merge(p.rename(columns={'periodo': '_per'}), on=['cod_cliente', 'des_categoria', '_per'], how='left').drop(columns='_per')
        t['ton_a_quitar'] = t['ton_a_quitar'].fillna(0.0)
    t['valor_atribuible_penalizado'] = t['valor_atribuible'] - t['ton_a_quitar']
    return t
