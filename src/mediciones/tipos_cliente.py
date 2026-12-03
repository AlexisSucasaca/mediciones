"""
Tipos de cliente (pedido de Clau, dic-2026) y brechas por grupo con el control abierto en los MISMOS grupos que la acción.

Tipos, por cliente x categoría x mes medido (mismo mes del año anterior = `pre`, mes medido = `post`):
  recurrente   pre > 0 y post > 0
  abandonador  pre > 0 y post = 0
  recuperado   pre = 0 y post > 0   (cliente que ya existía ese mes del año anterior)
  nuevo        pre = 0 y post > 0   y el cliente no existía ese mes del año anterior: solo volumen puro, nunca brecha (decisión previa)
  sin_compra   pre = 0 y post = 0

Grupos de reporte: 'recurrentes' (recurrente) y 'aband_recup' (abandonador + recuperado). 'nuevos_y_sin_compra' completa la descomposición.

Opción A (acordada): cada lado del par se clasifica por su PROPIA compra. El DiD de un par se descompone de forma aditiva:
    did_kg = (post_a - pre_a) - (post_c - pre_c)
           = sum_g [ (post_a - pre_a) * 1(tipo_a = g)  -  (post_c - pre_c) * 1(tipo_c = g) ]
así que la suma de los grupos es EXACTAMENTE la brecha integral. La brecha de un grupo usa como base de % el `pre` de los clientes de acción de ese grupo.
La brecha de recurrentes es una brecha condicionada (el tipo depende de lo que se compró en el mes medido): se rotula así; la integral es la medida limpia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIPOS = ('recurrente', 'abandonador', 'recuperado', 'nuevo', 'sin_compra')
GRUPO_DE_TIPO = {'recurrente': 'recurrentes', 'abandonador': 'aband_recup', 'recuperado': 'aband_recup',
                 'nuevo': 'nuevos_y_sin_compra', 'sin_compra': 'nuevos_y_sin_compra'}
GRUPOS = ('recurrentes', 'aband_recup', 'nuevos_y_sin_compra')


def clasificar_tipo(pre, post, nuevo=None):
    """Serie de tipos a partir de `pre` (mismo mes del año anterior) y `post` (mes medido). `nuevo`: True si el cliente no existía en `pre` (se separa de recuperado)."""
    pre, post = pd.to_numeric(pd.Series(pre), errors='coerce').fillna(0.0), pd.to_numeric(pd.Series(post), errors='coerce').fillna(0.0)
    es_nuevo = pd.Series(False, index=pre.index) if nuevo is None else pd.Series(nuevo, index=pre.index).fillna(False).astype(bool)
    cond = [(pre > 0) & (post > 0), (pre > 0) & (post <= 0), (pre <= 0) & (post > 0) & es_nuevo, (pre <= 0) & (post > 0)]
    return pd.Series(np.select(cond, ['recurrente', 'abandonador', 'nuevo', 'recuperado'], default='sin_compra'), index=pre.index)


def agregar_tipos(panel):
    """
    Agrega al panel por par (pre_accion, post_accion, pre_control, post_control; opcional nuevo_accion / nuevo_control) las columnas
    tipo_accion, tipo_control y, por cada grupo g: did_<g> (aporte al DiD en kg) y pre_accion_<g> (base de % de ese grupo).
    """
    p = panel.copy()
    p['tipo_accion'] = clasificar_tipo(p['pre_accion'], p['post_accion'], p['nuevo_accion'] if 'nuevo_accion' in p else None).values
    p['tipo_control'] = clasificar_tipo(p['pre_control'], p['post_control'], p['nuevo_control'] if 'nuevo_control' in p else None).values
    d_a, d_c = p['post_accion'] - p['pre_accion'], p['post_control'] - p['pre_control']
    for g in GRUPOS:
        en_a = p['tipo_accion'].map(GRUPO_DE_TIPO) == g
        en_c = p['tipo_control'].map(GRUPO_DE_TIPO) == g
        p[f'did_{g}'] = np.where(en_a, d_a, 0.0) - np.where(en_c, d_c, 0.0)
        p[f'pre_accion_{g}'] = np.where(en_a, p['pre_accion'], 0.0)
    return p


def brechas_por_grupo(panel, group_cols, bootstrap, **kw):
    """
    Brecha + IC por grupo con el MISMO bootstrap por par de la brecha integral. `bootstrap(panel, group_cols, **kw)` es `bootstrap_por_par`.
    Devuelve un DataFrame con columna `grupo` = 'integral' | 'recurrentes' | 'aband_recup' | 'nuevos_y_sin_compra', y n_accion_grupo / n_control_grupo
    (clientes de cada lado que caen en el grupo en esa celda; son los que sostienen la brecha del grupo).
    """
    p = agregar_tipos(panel)
    out = []
    integral = bootstrap(p, group_cols, **kw)
    out.append(integral.assign(grupo='integral', n_accion_grupo=integral['n_pares'], n_control_grupo=integral['n_pares']))
    for g in GRUPOS:
        pg = p.assign(did_kg=p[f'did_{g}'], pre_accion=p[f'pre_accion_{g}'])
        b = bootstrap(pg, group_cols, **kw)
        if len(b) == 0:
            continue
        en_a = (p['tipo_accion'].map(GRUPO_DE_TIPO) == g)
        en_c = (p['tipo_control'].map(GRUPO_DE_TIPO) == g)
        n = (p.assign(_a=en_a, _c=en_c).groupby(group_cols)[['_a', '_c']].sum().rename(columns={'_a': 'n_accion_grupo', '_c': 'n_control_grupo'}).reset_index())
        out.append(b.merge(n, on=group_cols, how='left').assign(grupo=g))
    res = pd.concat(out, ignore_index=True)
    return res[['grupo'] + [c for c in res.columns if c != 'grupo']]
