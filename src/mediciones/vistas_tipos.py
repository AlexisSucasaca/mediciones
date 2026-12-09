"""
Excel de las 4 brechas (recurrentes, abandonadores, nuevos, recuperados) y de las toneladas atribuibles, con el formato de `*_crecimiento_yoy_dex_oficina_*.xlsx`.

Hojas:
  · Total / Oficina / DEX / DEX x Oficina: SOLO el mes de cierre, por categoría (filas Total = suma de categorías). Brecha en TN y en pp sobre la base de acción en pares, y TN atribuibles.
  · Brecha mes a mes: categoría x mes, un bloque por brecha (integral, recurrentes, abandonadores, nuevos, recuperados), en pp.
  · Atribuible mes a mes: categoría x mes, TN atribuibles (recurrentes, nuevos + recuperados, total).
  · Datos / Datos_mes: tablas de las que salen todas las fórmulas.

Insumos (DataFrames de la vista previa / vigente): Toneladas, Brechas_par_mes, Brechas_por_grupo y, para cortar nuevos/recuperados por oficina y DEX,
Brechas_cliente_base_cero (sin ella esas dos brechas solo existen por categoría y mes: las columnas por oficina/DEX quedan en blanco y se avisa).
"""
import re

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as L

FUENTE = 'Arial'
AZUL, CLARO, GRIS, AMARILLO = '1F3864', 'EAF0F8', 'D9D9D9', 'FFFF00'
CATS_PILOTO = ('Galletas', 'Cereales')
ORDEN_CATS = ['Aceites', 'Detergentes', 'Galletas', 'Jabones de Lavar', 'Cereales', 'Lavavajillas', 'Pastas', 'Salsas', 'Shampoo', 'Suavizantes', 'Untables Domesticos']


def limpiar_oficina(s):
    return pd.Series(s).astype(str).str.replace(r'^PE\d+\s*-\s*(CM-)?', '', regex=True).str.strip().to_numpy()


# ───────────────────────────── 1) tablas de datos ─────────────────────────────
def tabla_corte(ton, par, cli, mes):
    """Una fila por categoría x oficina x DEX del mes de cierre con base, brechas por grupo (TN) y atribuible (TN)."""
    mes = pd.Timestamp(mes)
    llave = ['des_categoria', 'oficina', 'dex']
    p = par[pd.to_datetime(par['periodo']) == mes].copy()
    a, c = p['post_accion'] - p['pre_accion'], p['post_control'] - p['pre_control']
    p['rec'] = a * (p['post_accion'] > 0) - c * (p['post_control'] > 0)          # did_kg = rec + aba (aditivo exacto)
    p['aba'] = a * (p['post_accion'] == 0) - c * (p['post_control'] == 0)
    p['oficina'], p['dex'] = limpiar_oficina(p['des_oficina']), p['nom_compania_accion'].fillna('SIN DATO').astype(str)
    g_par = p.groupby(llave).agg(n_pares=('par_id', 'size'), base_ton=('pre_accion', 'sum'), rec_ton=('rec', 'sum'), aba_ton=('aba', 'sum'))
    g_par[['base_ton', 'rec_ton', 'aba_ton']] /= 1000.0
    t = ton[pd.to_datetime(ton['periodo']) == mes].copy()
    t['oficina'], t['dex'] = limpiar_oficina(t['des_oficina']), t['nom_compania'].fillna('SIN DATO').astype(str)
    t['atrib_ant'] = np.where(t['flg_estado_yoy'] == 'antiguo', t['valor_atribuible'], 0.0)
    t['atrib_nue'] = np.where(t['flg_estado_yoy'] == 'nuevo', t['valor_atribuible'], 0.0)
    g_t = t.groupby(llave).agg(atrib_ant_ton=('atrib_ant', 'sum'), atrib_nue_ton=('atrib_nue', 'sum'))
    out = g_par.join(g_t, how='outer')
    if cli is not None and len(cli):
        k = cli[pd.to_datetime(cli['periodo']) == mes].copy()
        k['oficina'], k['dex'] = limpiar_oficina(k['des_oficina']), k['nom_compania'].fillna('SIN DATO').astype(str)
        k['ok'] = k['did_kg'].notna() & k['apto_atribucion'].fillna(False).astype(bool)
        for grupo, pref in (('nuevos', 'nue'), ('recuperados', 'rec0')):
            kk = k[k['grupo'] == grupo]
            g = kk.groupby(llave).agg(**{f'n_{pref}': ('cod_cliente', 'size'), f'vol_{pref}_ton': ('actual_kg', 'sum')})
            g[f'vol_{pref}_ton'] /= 1000.0
            b = kk[kk['ok']].groupby(llave)['did_kg'].sum() / 1000.0
            g[f'brecha_{pref}_ton'] = b.reindex(g.index)
            g[f'n_{pref}_ok'] = kk[kk['ok']].groupby(llave).size().reindex(g.index).fillna(0).astype(int)
            out = out.join(g, how='outer')
    out = out.reset_index()
    for c in out.columns:
        if c not in llave:
            out[c] = pd.to_numeric(out[c], errors='coerce')
    cols_cero = [c for c in out.columns if c not in llave and not c.startswith('brecha_')]
    out[cols_cero] = out[cols_cero].fillna(0.0)
    return out


def tabla_mes(grp, ton, par=None):
    """Datos por categoría x mes: brechas por grupo (TN y base) desde Brechas_por_grupo y toneladas atribuibles desde Toneladas."""
    filas = []
    g = grp.copy() if grp is not None else pd.DataFrame(columns=['periodo', 'ambito', 'grupo', 'des_categoria'])
    if grp is None:  # sin Brechas_por_grupo: solo recurrentes/abandonadores, derivados de los pares
        p = par.copy()
        p['periodo'] = pd.to_datetime(p['periodo'])
        a, c = p['post_accion'] - p['pre_accion'], p['post_control'] - p['pre_control']
        p['rec'] = a * (p['post_accion'] > 0) - c * (p['post_control'] > 0)
        p['aba'] = a * (p['post_accion'] == 0) - c * (p['post_control'] == 0)
        for (per, cat), x in p.groupby(['periodo', 'des_categoria']):
            for tipo in ('rec', 'aba'):
                filas.append((per, cat, 'recurrentes' if tipo == 'rec' else 'abandonadores', 1, x[tipo].sum() / 1000.0, x['pre_accion'].sum() / 1000.0))
    else:
        g['periodo'] = pd.to_datetime(g['periodo'])
    base = g[(g['ambito'] == 'pares') & (g['grupo'] == 'integral')].set_index(['periodo', 'des_categoria'])
    base_t = base['base_accion_kg'] * base['n_pares'] / 1000.0 if len(base) else pd.Series(dtype=float)
    for r in g.itertuples(index=False):
        k = (r.periodo, r.des_categoria)
        if r.ambito == 'pares' and r.grupo in ('recurrentes', 'abandonadores'):
            filas.append((r.periodo, r.des_categoria, r.grupo, 1, r.brecha_ton_pares, base_t.get(k)))
        elif r.ambito == 'base_cero':
            ok = bool(r.apto_atribucion) and pd.notna(r.brecha_kg_total)
            filas.append((r.periodo, r.des_categoria, r.grupo, int(ok), r.brecha_kg_total / 1000.0 if ok else None, base_t.get(k) if ok else None))
        elif r.ambito == 'integral_4g':
            filas.append((r.periodo, r.des_categoria, 'integral_4g', 1, r.brecha_ton_total, r.base_accion_ton))
    brecha = pd.DataFrame(filas, columns=['periodo', 'categoria', 'tipo', 'apto', 'brecha_ton', 'base_ton'])
    t = ton[['periodo', 'des_categoria', 'flg_estado_yoy', 'toneladas_actual', 'valor_atribuible']].copy()
    t['periodo'] = pd.to_datetime(t['periodo'])
    t['tipo'] = np.where(t['flg_estado_yoy'] == 'nuevo', 'nuevos_y_recuperados', np.where(t['toneladas_actual'] > 0, 'recurrentes', 'abandonadores'))
    atrib = t.groupby(['periodo', 'des_categoria', 'tipo'], as_index=False).agg(atrib_ton=('valor_atribuible', 'sum'), actual_ton=('toneladas_actual', 'sum'))
    atrib = atrib.rename(columns={'des_categoria': 'categoria'})
    return brecha.sort_values(['tipo', 'periodo', 'categoria']), atrib.sort_values(['tipo', 'periodo', 'categoria'])


# ───────────────────────────── 2) escritura del Excel ─────────────────────────────
def _fuente(c, bold=False, color=None):
    c.font = Font(name=FUENTE, bold=bold, color=color)


def _encabezado(ws, fila, textos):
    for j, t in enumerate(textos, 1):
        c = ws.cell(fila, j, t)
        c.font = Font(name=FUENTE, bold=True, color='FFFFFF')
        c.fill = PatternFill('solid', fgColor=AZUL)
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    ws.row_dimensions[fila].height = 42


def _volcar(ws, df, fmt_fechas=('periodo',)):
    ws.append(list(df.columns))
    for r in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and np.isnan(v)) else (v.to_pydatetime() if isinstance(v, pd.Timestamp) else (v.item() if hasattr(v, 'item') else v)) for v in r])
    for c in ws[1]:
        c.font = Font(name=FUENTE, bold=True)
        c.fill = PatternFill('solid', fgColor=GRIS)
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.font = Font(name=FUENTE)
            if ws.cell(1, c.column).value in fmt_fechas:
                c.number_format = 'dd/mm/yyyy'
            elif isinstance(c.value, float):
                c.number_format = '0.0000'
    for j in range(1, ws.max_column + 1):
        ws.column_dimensions[L(j)].width = 16


COLS_CORTE = [  # (encabezado, formato, clave en Datos o fórmula con {r} y letras de otras columnas)
    ('N° pares', '#,##0', 'n_pares'), ('Base año ant. pares (TN)', '#,##0.0', 'base_ton'),
    ('Recurrentes (TN)', '#,##0.0', 'rec_ton'), ('Abandonadores (TN)', '#,##0.0', 'aba_ton'),
    ('N° nuevos', '#,##0', 'n_nue'), ('Nuevos vol. (TN)', '#,##0.0', 'vol_nue_ton'), ('Nuevos brecha (TN)', '#,##0.0', 'brecha_nue_ton'),
    ('N° recuperados', '#,##0', 'n_rec0'), ('Recuperados vol. (TN)', '#,##0.0', 'vol_rec0_ton'), ('Recuperados brecha (TN)', '#,##0.0', 'brecha_rec0_ton'),
    ('Integral 4 grupos (TN)', '#,##0.0', '=F{r}+G{r}+J{r}+M{r}'),
    ('Recurrentes (pp)', '+0.0%;-0.0%;0.0%', '=IF($E{r}>0,F{r}/$E{r},"—")'), ('Abandonadores (pp)', '+0.0%;-0.0%;0.0%', '=IF($E{r}>0,G{r}/$E{r},"—")'),
    ('Nuevos (pp)', '+0.0%;-0.0%;0.0%', '=IF($E{r}>0,J{r}/$E{r},"—")'), ('Recuperados (pp)', '+0.0%;-0.0%;0.0%', '=IF($E{r}>0,M{r}/$E{r},"—")'),
    ('Integral 4 grupos (pp)', '+0.0%;-0.0%;0.0%', '=IF($E{r}>0,N{r}/$E{r},"—")'),
    ('Atrib. antiguos (TN)', '#,##0.0', 'atrib_ant_ton'), ('Atrib. nuevos + recup. (TN)', '#,##0.0', 'atrib_nue_ton'), ('Atrib. total (TN)', '#,##0.0', '=T{r}+U{r}'),
]
# columnas: A cat · B oficina · C DEX · D n_pares · E base · F rec · G aba · H n_nue · I vol_nue · J brecha_nue · K n_rec0 · L vol_rec0 · M brecha_rec0 · N integral · O..R pp · S integral pp · T atrib ant · U atrib nue · V total


def _hoja_corte(wb, nombre, titulo, filas, mes, con_base_cero, n_datos):
    """filas: lista de (cat, oficina, dex) con '*' = todos. Datos de la hoja 'Datos'."""
    ws = wb.create_sheet(nombre)
    ws['A1'] = titulo
    ws['A1'].font = Font(name=FUENTE, bold=True, size=14)
    ws['A2'] = (f'{mes:%B %Y} · TN. Brecha en pp = TN de brecha / base del año anterior de la acción en pares (misma base que la brecha de pares). Integral = recurrentes + abandonadores + nuevos + recuperados. '
                'Atribuible: abandonadores = 0 por regla; nuevos + recup. = techo del IC80 de su estrato.')
    ws['A2'].font = Font(name=FUENTE, italic=True, size=9)
    _encabezado(ws, 4, ['Categoría', 'Oficina', 'DEX'] + [c[0] for c in COLS_CORTE] + ['Observación'])
    R = lambda col: f'Datos!${col}$2:${col}${n_datos}'
    # columna de Datos por clave (orden fijo de _volcar de tabla_corte)
    for i, (cat, ofi, dex) in enumerate(filas):
        r = 5 + i
        ws.cell(r, 1, 'Total' if cat == '*' else cat)
        ws.cell(r, 2, 'Todas' if ofi == '*' else ofi)
        ws.cell(r, 3, 'Todos' if dex == '*' else dex)
        crit = f'{R("A")},{_ref(r, 1, cat)},{R("B")},{_ref(r, 2, ofi)},{R("C")},{_ref(r, 3, dex)}'
        for j, (enc, fmt, key) in enumerate(COLS_CORTE, 4):
            c = ws.cell(r, j)
            if key.startswith('='):
                c.value = key.format(r=r)
            elif key in COL_DATOS:
                if key.startswith(('n_nue', 'n_rec0', 'vol_nue', 'vol_rec0', 'brecha_')) and not con_base_cero:
                    c.value = None
                else:
                    c.value = f'=SUMIFS({R(COL_DATOS[key])},{crit})'
            c.number_format = fmt
        if not con_base_cero:
            ws.cell(r, 14).value = '—'
            ws.cell(r, 19).value = '—'
            ws.cell(r, 17).value = None
            ws.cell(r, 18).value = None
        else:
            ws.cell(r, len(COLS_CORTE) + 4).value = (f'=IF(H{r}>SUMIFS({R(COL_DATOS["n_nue_ok"])},{crit}),"nuevos sin estrato apto: su brecha no está en la integral. ","")&'
                                                    f'IF(K{r}>SUMIFS({R(COL_DATOS["n_rec0_ok"])},{crit}),"recuperados sin estrato apto: su brecha no está en la integral.","")')
        for j in range(1, len(COLS_CORTE) + 4):
            c = ws.cell(r, j)
            _fuente(c, bold=(cat == '*'))
            if cat == '*':
                c.fill = PatternFill('solid', fgColor=CLARO)
            elif cat in CATS_PILOTO:
                c.fill = PatternFill('solid', fgColor=AMARILLO)
    ws.freeze_panes = 'D5'
    ws.auto_filter.ref = f'A4:{L(len(COLS_CORTE) + 4)}{4 + len(filas)}'
    for j, w in enumerate([18, 20, 34] + [11] * len(COLS_CORTE) + [40], 1):
        ws.column_dimensions[L(j)].width = w
    return ws


def _ref(r, col, valor):
    """Criterio de SUMIFS: comodín '*' si es 'todos', o la celda de la propia fila."""
    return '"*"' if valor == '*' else f'${L(col)}{r}'


COL_DATOS = {}   # clave -> letra de columna en la hoja Datos (se llena al volcar)


def _bloque_mes(ws, fila0, titulo, tipos, cats, meses, R, fmt, es_pp, hoja_datos_cols):
    """Un bloque categoría x mes. es_pp: brecha/base (SUMIFS de brecha / SUMIFS de base, solo filas aptas). Si no, suma de TN atribuibles."""
    ws.cell(fila0, 1, titulo).font = Font(name=FUENTE, bold=True, size=12)
    _encabezado(ws, fila0 + 1, ['Categoría'] + [None] * len(meses) + ['Total general'])
    for j, m in enumerate(meses):
        c = ws.cell(fila0 + 1, 2 + j, pd.Timestamp(m).to_pydatetime())
        c.number_format = 'dd/mm/yyyy'
    tc = 2 + len(meses)
    for i, cat in enumerate(cats + ['Total general']):
        r = fila0 + 2 + i
        ws.cell(r, 1, cat)
        for j in range(len(meses) + 1):
            col = 2 + j
            per = f',{R("A")},{L(col)}${fila0 + 1}' if j < len(meses) else ''
            cat_c = f',{R("B")},$A{r}' if cat != 'Total general' else ''
            if es_pp:
                crit = f'{R("C")},"{tipos[0]}",{R("D")},1{cat_c}{per}'
                f = f'=IF(SUMIFS({R("F")},{crit})=0,"n/a",SUMIFS({R("E")},{crit})/SUMIFS({R("F")},{crit}))'
            else:
                partes = [f'SUMIFS({R("D")},{R("C")},"{t}"{cat_c}{per})' for t in tipos]
                f = '=' + '+'.join(partes)
            c = ws.cell(r, col, f)
            c.number_format = fmt
            _fuente(c, bold=(cat == 'Total general' or col == tc))
            if cat == 'Total general':
                c.fill = PatternFill('solid', fgColor=GRIS)
            elif cat in CATS_PILOTO:
                c.fill = PatternFill('solid', fgColor=AMARILLO)
        a = ws.cell(r, 1)
        _fuente(a, bold=(cat == 'Total general'))
        if cat == 'Total general':
            a.fill = PatternFill('solid', fgColor=GRIS)
        elif cat in CATS_PILOTO:
            a.fill = PatternFill('solid', fgColor=AMARILLO)
    return fila0 + 2 + len(cats) + 3


def generar_excel(ton, par, grp, cli, mes, salida, programa='cpb'):
    """Escribe el Excel. `cli` puede ser None (entonces las brechas de nuevos/recuperados por oficina/DEX quedan sin calcular)."""
    mes = pd.Timestamp(mes)
    con_bc = cli is not None and len(cli) > 0
    corte = tabla_corte(ton, par, cli, mes)
    cats = [c for c in ORDEN_CATS if c in set(corte['des_categoria'])] + sorted(set(corte['des_categoria']) - set(ORDEN_CATS))
    wb = Workbook()
    wb.remove(wb.active)
    # Datos (grano categoría x oficina x DEX) — se crea al final para conocer n, pero las columnas se fijan ya
    COL_DATOS.clear()
    d_cols = [c for c in ['des_categoria', 'oficina', 'dex', 'n_pares', 'base_ton', 'rec_ton', 'aba_ton', 'atrib_ant_ton', 'atrib_nue_ton', 'n_nue', 'n_nue_ok', 'vol_nue_ton', 'brecha_nue_ton',
                          'n_rec0', 'n_rec0_ok', 'vol_rec0_ton', 'brecha_rec0_ton'] if c in corte.columns]
    d = corte[d_cols].copy()
    for j, c in enumerate(d_cols, 1):
        COL_DATOS[c] = L(j)
    wd = wb.create_sheet('Datos')
    _volcar(wd, d)
    n_datos = wd.max_row
    if not con_bc:
        for c in ('n_nue', 'n_nue_ok', 'vol_nue_ton', 'brecha_nue_ton', 'n_rec0', 'n_rec0_ok', 'vol_rec0_ton', 'brecha_rec0_ton'):
            COL_DATOS.setdefault(c, 'A')
    # hojas de corte
    filas_tot = [('*', '*', '*')] + [(c, '*', '*') for c in cats]
    _hoja_corte(wb, 'Total', f'Total {mes:%B %Y}', filas_tot, mes, con_bc, n_datos)
    oficinas = sorted(corte['oficina'].unique())
    filas_of = [x for o in oficinas for x in [('*', o, '*')] + [(c, o, '*') for c in cats]]
    _hoja_corte(wb, 'Oficina', 'Por oficina', filas_of, mes, con_bc, n_datos)
    dexs = sorted(corte['dex'].unique())
    filas_dx = [x for dx in dexs for x in [('*', '*', dx)] + [(c, '*', dx) for c in cats if ((corte['des_categoria'] == c) & (corte['dex'] == dx)).any()]]
    _hoja_corte(wb, 'DEX', 'Por DEX', filas_dx, mes, con_bc, n_datos)
    pares_dx = corte[['oficina', 'dex']].drop_duplicates().sort_values(['dex', 'oficina']).itertuples(index=False)
    filas_dxo = []
    for o, dx in pares_dx:
        filas_dxo += [('*', o, dx)] + [(c, o, dx) for c in cats if ((corte['des_categoria'] == c) & (corte['dex'] == dx) & (corte['oficina'] == o)).any()]
    _hoja_corte(wb, 'DEX x Oficina', 'Por DEX × oficina', filas_dxo, mes, con_bc, n_datos)
    # mes a mes
    bre_m, atr_m = tabla_mes(grp, ton, par)
    meses = sorted(bre_m['periodo'].unique())
    wm = wb.create_sheet('Datos_mes')
    _volcar(wm, bre_m)
    n1 = wm.max_row
    start = n1 + 3
    wm.cell(start - 1, 1, 'Atribuible (tabla)')
    ha = list(atr_m.columns)
    for j, t in enumerate(ha, 1):
        c = wm.cell(start, j, t)
        c.font = Font(name=FUENTE, bold=True)
        c.fill = PatternFill('solid', fgColor=GRIS)
    for i, r in enumerate(atr_m.itertuples(index=False)):
        for j, v in enumerate(r, 1):
            wm.cell(start + 1 + i, j, v.to_pydatetime() if isinstance(v, pd.Timestamp) else (float(v) if isinstance(v, (np.floating,)) else v))
    n2 = start + len(atr_m)
    Rb = lambda col: f"Datos_mes!${col}$2:${col}${n1}"
    Ra = lambda col: f"Datos_mes!${col}${start + 1}:${col}${n2}"
    wb_ = wb.create_sheet('Brecha mes a mes', 1)
    wb_['A1'] = 'Brecha mes a mes por categoría (pp sobre la base de acción en pares)'
    wb_['A1'].font = Font(name=FUENTE, bold=True, size=14)
    wb_['A2'] = 'Integral = recurrentes + abandonadores + nuevos + recuperados. n/a = estrato de nuevos/recuperados sin n suficiente o historia desbalanceada (no se imputa; queda fuera del total).'
    wb_['A2'].font = Font(name=FUENTE, italic=True, size=9)
    fila = 4
    for tipo, tit in (('integral_4g', 'Integral 4 grupos'), ('recurrentes', 'Recurrentes'), ('abandonadores', 'Abandonadores'), ('nuevos', 'Nuevos'), ('recuperados', 'Recuperados')):
        if tipo not in set(bre_m['tipo']):
            continue
        fila = _bloque_mes(wb_, fila, tit, [tipo], cats, meses, Rb, '+0.0%;-0.0%;0.0%', True, None)
    wb_.column_dimensions['A'].width = 24
    for j in range(2, len(meses) + 3):
        wb_.column_dimensions[L(j)].width = 11
    wb_.freeze_panes = 'B4'
    wa = wb.create_sheet('Atribuible mes a mes', 2)
    wa['A1'] = 'Toneladas atribuibles por categoría y mes (TN)'
    wa['A1'].font = Font(name=FUENTE, bold=True, size=14)
    wa['A2'] = 'Nuevos y recuperados van juntos (la hoja Toneladas no los distingue). Abandonadores: 0 por regla (no compraron el mes).'
    wa['A2'].font = Font(name=FUENTE, italic=True, size=9)
    fila = 4
    for tipos, tit in ((['recurrentes', 'abandonadores', 'nuevos_y_recuperados'], 'Total atribuible'), (['recurrentes'], 'Recurrentes'), (['nuevos_y_recuperados'], 'Nuevos y recuperados')):
        fila = _bloque_mes(wa, fila, tit, tipos, cats, meses, Ra, '#,##0.0;(#,##0.0);-', False, None)
    wa.column_dimensions['A'].width = 24
    for j in range(2, len(meses) + 3):
        wa.column_dimensions[L(j)].width = 11
    wa.freeze_panes = 'B4'
    nt = wb.create_sheet('Notas')
    notas = [f'{programa.upper()} · corte {mes:%Y-%m}. Fuente: Toneladas, Brechas_par_mes, Brechas_por_grupo' + (' y Brechas_cliente_base_cero.' if con_bc else '.'),
             'Recurrentes + abandonadores salen de los pares: did_kg = (post_a−pre_a)·1(a compra) − (post_c−pre_c)·1(c compra) + el mismo término para quien no compra (aditivo exacto).',
             'Nuevos y recuperados se comparan con el control base cero de su estrato (historia de compra × oficina × DEX × segmento); su brecha por cliente es la compra del mes menos la media de su estrato.',
             'Solo suman nuevos/recuperados de estratos aptos (n suficiente y balance OK); el resto queda como n/a y no se imputa.']
    if not con_bc:
        notas.append('AVISO: esta corrida no trae Brechas_cliente_base_cero, por eso las brechas de nuevos/recuperados por oficina y DEX están en blanco (por categoría y mes sí están). Vuelve a correr el mes con el código actualizado.')
    for t in notas:
        nt.append([t])
        nt.cell(nt.max_row, 1).font = Font(name=FUENTE)
    nt.column_dimensions['A'].width = 160
    wb.move_sheet('Notas', offset=-(len(wb.sheetnames) - 1))
    wb.save(salida)
    return salida
