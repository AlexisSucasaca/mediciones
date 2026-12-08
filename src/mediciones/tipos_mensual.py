"""
Tipos de cliente y brechas por grupo para la familia MENSUAL (CPB y CPM). Pedido de Clau (dic-2026).

Tipos, por cliente x categoría x mes medido (pre = mismo mes del año anterior, post = mes medido):
  recurrente    pre > 0 y post > 0
  abandonador   pre > 0 y post = 0
  recuperado    pre = 0, post > 0 y el cliente YA existía ese mes del año anterior
  nuevo         pre = 0, post > 0 y el cliente se creó DESPUÉS de ese mes (fec_creacion > periodo_ant; misma regla de atribucion.py)

DOS bloques de medición, porque el contrafactual es distinto:

  1) PARES (recurrentes y abandonadores). Son los pares del matching húngaro (todos tienen pre > 0 en los dos lados), cada lado clasificado por su PROPIA
     compra (opción A). El DiD del par se descompone de forma aditiva:  did_kg = sum_g [ (post_a-pre_a)·1(tipo_a=g) - (post_c-pre_c)·1(tipo_c=g) ],
     así que recurrentes + abandonadores = la brecha integral de los pares, EXACTO. La brecha de un grupo se reporta como aporte en puntos sobre la base
     total de acción (suma al integral) y, aparte, sobre la base propia del grupo. La de recurrentes es condicionada (el tipo depende de lo que se compró).

  2) ESTRATO BASE CERO (nuevos y recuperados). No hay pre: no hay DiD ni pares. El contrafactual de cada cliente de acción es el volumen medio del CONTROL
     con base cero de su mismo estrato (tipo, banda de historial en la ventana de 12 meses, oficina, compañía/DEX, segmento), con cascada si el estrato no
     tiene control suficiente: se suelta primero la geografía y la historia se conserva hasta el final. brecha = suma(post_acción - media_post_control_del_estrato) en kg. IC por bootstrap bayesiano (pesos Exp(1)) de AMBOS lados.
     Sin tendencias paralelas posibles: se reporta el balance (SMD) de la historia previa. Población = la del pool de la celda (activos: historia en la ventana
     o compra actual), la misma de los nuevos de siempre; los activos sin historia que no compran ahora no están, así que la brecha del estrato SIN historia
     mide el tamaño de la compra, no la incidencia (conservador).
     Fracción atribuible f = brecha / volumen actual de acción del tipo; su banda IC80 acota el atribuible de cada cliente igual que en los antiguos
     (un cliente base cero tiene crecimiento infinito, así que recibe el techo de la banda), con piso en cero.
"""
from __future__ import annotations

import zlib
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from .metodologia.inferencia import N_MIN_PARES, bootstrap_por_cliente
from .parametros import N_BOOT, NIVELES_IC, SEED_BOOT

GRUPOS_PARES = ('recurrentes', 'abandonadores')
TIPOS_BASE_CERO = ('nuevo', 'recuperado')
CLAVES_ESTRATO = ['banda_hist', 'des_oficina', 'nom_compania', 'des_segmento_transaccional']   # la cascada suelta primero la geografía (el final); la historia previa y tipo_b nunca se sueltan hasta el último nivel
MIN_CT_ESTRATO = 5            # control mínimo para fiarse de la media de un estrato; si no, se sube un nivel
CAP_PCTL = 99.5               # misma winsorización por celda del panel de pares
SMD_MAX = 0.25                # |diferencia estandarizada| de la historia previa por debajo de la cual el estrato se considera balanceado


# ───────────────────────────── 1) pares: recurrentes / abandonadores ─────────────────────────────
def agregar_tipos_pares(panel):
    """Agrega al panel de pares tipo_accion/tipo_control y, por grupo g: did_<g> (aporte al DiD, kg) y pre_accion_<g> (base propia de acción)."""
    p = panel.copy()

    def _tipo(pre, post):
        return np.select([(pre > 0) & (post > 0), (pre > 0) & (post <= 0)], ['recurrente', 'abandonador'], default='otro')

    p['tipo_accion'] = _tipo(p['pre_accion'].to_numpy(), p['post_accion'].to_numpy())
    p['tipo_control'] = _tipo(p['pre_control'].to_numpy(), p['post_control'].to_numpy())
    d_a, d_c = p['post_accion'] - p['pre_accion'], p['post_control'] - p['pre_control']
    for g, t in zip(GRUPOS_PARES, ('recurrente', 'abandonador')):
        en_a, en_c = p['tipo_accion'] == t, p['tipo_control'] == t
        p[f'did_{g}'] = np.where(en_a, d_a, 0.0) - np.where(en_c, d_c, 0.0)
        p[f'pre_accion_{g}'] = np.where(en_a, p['pre_accion'], 0.0)
    return p


def _boot(panel, group_cols, did, pre):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return bootstrap_por_cliente(panel.assign(did_kg=did, pre_accion=pre), group_cols)


def brechas_pares_por_tipo(panel, group_cols):
    """
    Brecha por grupo sobre los pares con el MISMO bootstrap por cliente de la brecha integral. Devuelve una fila por celda x grupo ('integral' | 'recurrentes' |
    'abandonadores'): brecha_pct = aporte en pp sobre la base TOTAL de acción (los grupos suman el integral); brecha_pct_propia = sobre la base de acción del grupo.
    """
    p = agregar_tipos_pares(panel)
    group_cols = list(group_cols)
    out = []
    integral = _boot(p, group_cols, p['did_kg'], p['pre_accion'])
    out.append(integral.assign(grupo='integral', n_accion_grupo=integral['n_pares'], n_control_grupo=integral['n_pares'], brecha_pct_propia=integral['brecha_pct']))
    for g in GRUPOS_PARES:
        b = _boot(p, group_cols, p[f'did_{g}'], p['pre_accion'])
        if len(b) == 0:
            continue
        propia = _boot(p, group_cols, p[f'did_{g}'], p[f'pre_accion_{g}'])
        b = b.merge(propia[group_cols + ['brecha_pct']].rename(columns={'brecha_pct': 'brecha_pct_propia'}), on=group_cols, how='left')
        t = 'recurrente' if g == 'recurrentes' else 'abandonador'
        n = (p.assign(_a=p['tipo_accion'] == t, _c=p['tipo_control'] == t).groupby(group_cols)[['_a', '_c']].sum()
             .rename(columns={'_a': 'n_accion_grupo', '_c': 'n_control_grupo'}).reset_index())
        out.append(b.merge(n, on=group_cols, how='left').assign(grupo=g))
    res = pd.concat(out, ignore_index=True)
    res['ambito'] = 'pares'
    return res[['ambito', 'grupo'] + [c for c in res.columns if c not in ('ambito', 'grupo')]]


# ───────────────────────────── 2) estrato base cero: nuevos / recuperados ─────────────────────────────
def marcar_nuevo(fec_creacion, periodo_ant):
    """True si el cliente se creó después del mes comparado (misma regla que atribucion.estado_yoy 'cliente_creado'); fecha desconocida = recuperado."""
    f = pd.to_datetime(pd.Series(fec_creacion), errors='coerce')
    return (f.notna() & (f > pd.Timestamp(periodo_ant))).to_numpy()


def banda_historial(n_meses, x_hist=None):
    """
    Banda de historia previa en la ventana: meses EXACTOS con compra (0..11) x mitad del volumen histórico (log1p del peso de 12 meses) entre quienes tienen historia.
    La historia es lo que más explica la compra actual y la acción suele tener más que el control: bandas gruesas dejaban un sesgo (en una simulación sin efecto,
    +12 % con terciles de 4 tramos de meses; ~0 con meses exactos). La cascada conserva esta banda hasta el final: sin control de su misma historia no hay comparación.
    """
    n = np.asarray(n_meses).astype(int)
    nb = n.astype(str).astype(object)
    if x_hist is None:
        return nb
    x = np.asarray(x_hist, dtype=float)
    con = n > 0
    if con.sum() >= 3:
        q = np.digitize(x, np.quantile(x[con], [0.5]))
        nb = np.where(con, np.char.add(np.char.add(nb.astype(str), '|h'), q.astype(str)), nb)
    return nb


def _asignar_estratos(ac, ct, claves):
    """
    Para cada cliente de acción, el estrato más fino (cascada: se sueltan las claves del final, la geografía primero) con >= MIN_CT_ESTRATO controles del MISMO tipo_b y la MISMA banda de historia.
    Devuelve (nivel, id_estrato, tabla): nivel/id = -1 si no hay control. `tabla` (índice = id): nivel, claves, n_ct, media de post y de la historia del control.
    """
    n = len(ac)
    nivel = np.full(n, -1, dtype=int)
    sid = np.full(n, -1, dtype=int)
    filas = []
    for k in range(len(claves), 0, -1):                       # nunca baja de [tipo_b, banda_hist]: sin control de su misma historia = sin soporte común (no se compara contra cualquiera)
        cols = ['tipo_b'] + list(claves[:k])
        g = ct.groupby(cols, sort=False).agg(n_ct=('post', 'size'), y_ct=('post', 'mean'), x_ct=('x_hist', 'mean')).reset_index()
        g = g[g['n_ct'] >= MIN_CT_ESTRATO]
        if g.empty:
            continue
        g['_sid'] = np.arange(len(g))
        m = ac[cols].merge(g, on=cols, how='left')                 # left conserva el orden de `ac`
        hit = m['_sid'].notna().to_numpy() & (nivel < 0)
        if not hit.any():
            continue
        sel = g[g['_sid'].isin(np.unique(m['_sid'].to_numpy()[hit]))].copy()
        sel['nivel'] = k
        base = len(filas)
        final = {int(o): base + i for i, o in enumerate(sel['_sid'])}
        filas.extend(sel.drop(columns='_sid').to_dict('records'))
        sid[hit] = [final[int(v)] for v in m['_sid'].to_numpy()[hit]]
        nivel[hit] = k
    return nivel, sid, pd.DataFrame(filas)


def _membresia_ct(ct, tabla, claves):
    """Matriz esparsa n_ct x S: 1 si el control pertenece al estrato s (nivel + clave) de la tabla."""
    ctk = ct[['tipo_b'] + list(claves)].copy()
    ctk['_i'] = np.arange(len(ct))
    rows, cols = [], []
    for k, grp in tabla.groupby('nivel'):
        cc = ['tipo_b'] + list(claves[:int(k)])
        m = ctk[cc + ['_i']].merge(grp[cc].assign(_s=grp.index.to_numpy()), on=cc, how='inner')
        rows.append(m['_i'].to_numpy()); cols.append(m['_s'].to_numpy())
    r, c = (np.concatenate(rows), np.concatenate(cols)) if rows else (np.array([], int), np.array([], int))
    return sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(ct), len(tabla)))


def estimar_estrato(ac, ct, claves=CLAVES_ESTRATO, n_boot=N_BOOT, seed=None, niveles_ic=NIVELES_IC, chunk=200):
    """
    ac / ct: DataFrames con tipo_b, las claves de estrato, `post` (kg, ya winsorizado) y `x_hist` (log1p de la historia previa, para el balance).
    Devuelve dict con la brecha del tipo y la tabla por cliente de acción (did_kg = post - media del control de su estrato; NaN si no hay control).
    """
    ac = ac.reset_index(drop=True)
    ct = ct.reset_index(drop=True)
    nivel, sid, tabla = _asignar_estratos(ac, ct, claves)
    asig = sid >= 0
    por_cliente = ac.assign(nivel_estrato=np.where(asig, nivel, np.nan))
    por_cliente['did_kg'] = np.nan
    res = {'n_accion': len(ac), 'n_control': len(ct), 'n_accion_asignados': int(asig.sum()), 'pct_sin_soporte': float(100 * (1 - asig.mean())) if len(ac) else np.nan,
           'por_cliente': por_cliente}
    if not asig.any():
        return res
    y_a, x_a, s_a = ac['post'].to_numpy(float)[asig], ac['x_hist'].to_numpy(float)[asig], sid[asig]
    # usar solo los estratos efectivamente asignados
    usados, s_loc = np.unique(s_a, return_inverse=True)
    tabla = tabla.loc[usados].reset_index(drop=True)
    S = len(tabla)
    M_a = sparse.csr_matrix((np.ones(len(s_loc)), (np.arange(len(s_loc)), s_loc)), shape=(len(s_loc), S))
    M_c = _membresia_ct(ct, tabla, claves)
    y_c = ct['post'].to_numpy(float)
    N_s = np.asarray(M_a.sum(axis=0)).ravel()
    yc_obs = tabla['y_ct'].to_numpy(float)
    did_obs = float(y_a.sum() - (N_s * yc_obs).sum())
    vol_obs = float(y_a.sum())
    por_cliente.loc[asig, 'did_kg'] = y_a - yc_obs[s_loc]
    # balance de la historia previa: media de acción vs media del control re-ponderado a la composición de acción
    x_syn = tabla['x_ct'].to_numpy(float)[s_loc]
    sd = np.sqrt((np.var(x_a) + np.var(ct['x_hist'].to_numpy(float))) / 2) or np.nan
    smd = float((x_a.mean() - x_syn.mean()) / sd) if sd and np.isfinite(sd) else np.nan

    rng = np.random.default_rng([SEED_BOOT if seed is None else seed, 0])
    d_b, v_b = [], []
    for s0 in range(0, n_boot, chunk):
        b = min(chunk, n_boot - s0)
        Wa, Wc = rng.exponential(size=(b, len(y_a))), rng.exponential(size=(b, len(y_c)))
        Na = np.asarray((M_a.T @ Wa.T).T)                                  # b x S : peso de acción por estrato
        den = np.asarray((M_c.T @ Wc.T).T)                                 # b x S : peso de control por estrato
        num = np.asarray((M_c.T @ (Wc * y_c).T).T)
        with np.errstate(divide='ignore', invalid='ignore'):
            yc_b = np.where(den > 0, num / den, yc_obs)
        vol = Wa @ y_a
        d_b.append(vol - (Na * yc_b).sum(axis=1)); v_b.append(vol)
    d_b, v_b = np.concatenate(d_b), np.concatenate(v_b)
    with np.errstate(divide='ignore', invalid='ignore'):
        f_b = np.where(v_b > 0, 100 * d_b / v_b, np.nan)
    f_obs = 100 * did_obs / vol_obs if vol_obs > 0 else np.nan
    res.update({'brecha_kg_total': did_obs, 'volumen_accion_kg': vol_obs, 'brecha_pct': f_obs, 'smd_historia': smd,
                'balance_ok': bool(np.isfinite(smd) and abs(smd) <= SMD_MAX),
                'p_valor': float(2 * min((d_b <= 0).mean(), (d_b >= 0).mean())),
                'nivel_medio': float(np.mean(nivel[asig])), 'pct_estrato_fino': float(100 * np.mean(nivel[asig] == len(claves)))})
    for nv in niveles_ic:
        a = 1 - nv / 100
        q = [100 * a / 2, 100 * (1 - a / 2)]
        lo, hi = np.percentile(d_b, q)
        lo_p, hi_p = np.nanpercentile(f_b, q)
        res.update({f'ic_kg_inf_{nv}': lo, f'ic_kg_sup_{nv}': hi, f'ic_pct_inf_{nv}': lo_p, f'ic_pct_sup_{nv}': hi_p,
                    f'significativo_{nv}': bool(lo > 0 or hi < 0)})
    return res


def brechas_base_cero_celda(t, cat, b0, n_boot=N_BOOT, n_min=N_MIN_PARES):
    """
    Estrato base cero de UNA celda (mes x categoría). `b0`: DataFrame del pool con rol (AC/CT), actual_kg, n_meses, peso_12m, nuevo (bool) y atributos.
    Devuelve (filas, clientes): filas = una por tipo ('nuevos', 'recuperados') con la brecha en el esquema de df_brechas_grupo; clientes = acción con su did y estrato.
    """
    if b0 is None or len(b0) == 0:
        return [], pd.DataFrame()
    b = b0.copy()
    b['cod_cliente'] = b.index.to_numpy()                                             # el índice del pool es el cliente: se conserva para la tabla por cliente
    for c in ('des_oficina', 'nom_compania', 'des_segmento_transaccional'):
        b[c] = b[c].astype(object).where(b[c].notna(), 'SIN DATO')
    b['tipo_b'] = np.where(b['nuevo'], 'nuevo', 'recuperado')
    b['x_hist'] = np.log1p(b['peso_12m'].to_numpy(float))
    pos = b['actual_kg'].to_numpy(float)
    pos = pos[pos > 0]
    tope = float(np.quantile(pos, CAP_PCTL / 100)) if len(pos) else np.inf
    b['post'] = np.minimum(b['actual_kg'].to_numpy(float), tope)
    filas, clientes = [], []
    for tb in TIPOS_BASE_CERO:
        bb = b[b['tipo_b'] == tb]
        bb = bb.assign(banda_hist=banda_historial(bb['n_meses'], bb['x_hist']))          # terciles dentro del tipo y la celda (acción y control juntos)
        ac, ct = bb[bb['rol'] == 'AC'], bb[bb['rol'] == 'CT']
        grupo = 'nuevos' if tb == 'nuevo' else 'recuperados'
        fila = {'ambito': 'base_cero', 'grupo': grupo, 'periodo': t, 'des_categoria': cat, 'periodo_str': t.strftime('%Y-%m'),
                'n_accion_grupo': len(ac), 'n_control_grupo': len(ct), 'cumple_n_min': False, 'n_pares': 0}
        for nv in NIVELES_IC:                               # columnas siempre presentes (NaN si no hay brecha que reportar)
            fila.update({f'ic_kg_inf_{nv}': np.nan, f'ic_kg_sup_{nv}': np.nan, f'ic_pct_inf_{nv}': np.nan, f'ic_pct_sup_{nv}': np.nan,
                         f'significativo_{nv}': np.nan})
        fila.update({'brecha_kg_total': np.nan, 'brecha_pct': np.nan, 'p_valor': np.nan, 'apto_atribucion': False})
        if len(ac) == 0:
            filas.append(fila); continue
        sem = zlib.crc32(repr((t.strftime('%Y-%m'), cat, tb)).encode())
        r = estimar_estrato(ac, ct, n_boot=n_boot, seed=sem)
        pc = r.pop('por_cliente')
        cumple = r['n_accion_asignados'] >= n_min and 'brecha_kg_total' in r
        fila.update({k: v for k, v in r.items()})
        fila['cumple_n_min'] = bool(cumple)
        fila['apto_atribucion'] = bool(cumple and r.get('balance_ok', False))     # sin n suficiente o con la historia desbalanceada, su banda no se usa para atribuir
        fila['n_pares'] = r['n_accion_asignados']
        if not cumple:                                    # sin n suficiente no se reporta la brecha ni su IC (igual que los pares con < N_MIN_PARES)
            for k in [k for k in fila if k.startswith(('ic_', 'significativo_')) or k in ('brecha_kg_total', 'brecha_pct', 'p_valor')]:
                fila[k] = np.nan
        filas.append(fila)
        clientes.append(pc.assign(periodo=t, des_categoria=cat, grupo=grupo, cumple_n_min=cumple, apto_atribucion=fila['apto_atribucion']))
    return filas, (pd.concat(clientes, ignore_index=True) if clientes else pd.DataFrame())


COLS_CLIENTE_BASE_CERO = ['periodo', 'des_categoria', 'grupo', 'cod_cliente', 'des_oficina', 'nom_compania', 'des_segmento_transaccional', 'actual_kg', 'did_kg',
                          'nivel_estrato', 'cumple_n_min', 'apto_atribucion']


def integral_cuatro_grupos(df_grupo):
    """
    Brecha integral del 100 % de los clientes (recurrentes + abandonadores + nuevos + recuperados) por celda (mes x categoría). Devuelve una fila por celda con ambito='integral_4g'.
      · base = volumen del año anterior de la acción de los pares (misma base que la brecha de pares); nuevos/recuperados no tienen base, solo aportan al numerador.
      · brecha_pct = aporte total en pp; aporte_pp_<grupo> = aporte de cada grupo (suman la integral).
      · IC por nivel: se combinan las distancias del punto a cada extremo de los dos bloques con raíz de suma de cuadrados (pares y base cero son clientes disjuntos con
        bootstraps independientes) → aproximación normal, NO un bootstrap conjunto.
      · Solo entran los grupos base cero con n suficiente y balance OK (apto_atribucion); si falta alguno, integral_completa=False y ese grupo no suma (no se imputa).
    """
    if df_grupo is None or len(df_grupo) == 0:
        return pd.DataFrame()
    par = df_grupo[df_grupo['ambito'] == 'pares']
    b0 = df_grupo[df_grupo['ambito'] == 'base_cero']
    filas = []
    for (t, cat), ip in par[par['grupo'] == 'integral'].groupby(['periodo', 'des_categoria']):
        ip = ip.iloc[0]
        base_t = float(ip['base_accion_kg']) * float(ip['n_pares']) / 1000.0               # t del año anterior de la acción en pares
        if not base_t > 0:
            continue
        aportes = {g: np.nan for g in ('recurrentes', 'abandonadores', 'nuevos', 'recuperados')}
        for g in ('recurrentes', 'abandonadores'):
            r = par[(par['periodo'] == t) & (par['des_categoria'] == cat) & (par['grupo'] == g)]
            aportes[g] = 100.0 * float(r['brecha_ton_pares'].iloc[0]) / base_t if len(r) else np.nan
        pt, lo_p, hi_p = float(ip['brecha_ton_pares']), {}, {}
        for nv in NIVELES_IC:
            lo_p[nv], hi_p[nv] = float(ip[f'ic_ton_pares_inf_{nv}']), float(ip[f'ic_ton_pares_sup_{nv}'])
        tot, dlo, dhi, completa = pt, {nv: (pt - lo_p[nv]) ** 2 for nv in NIVELES_IC}, {nv: (hi_p[nv] - pt) ** 2 for nv in NIVELES_IC}, True
        for g in ('nuevos', 'recuperados'):
            r = b0[(b0['periodo'] == t) & (b0['des_categoria'] == cat) & (b0['grupo'] == g)]
            if len(r) == 0 or not bool(r['apto_atribucion'].iloc[0]):
                completa = False
                continue
            r = r.iloc[0]
            x = float(r['brecha_kg_total']) / 1000.0
            aportes[g] = 100.0 * x / base_t
            tot += x
            for nv in NIVELES_IC:
                dlo[nv] += (x - float(r[f'ic_kg_inf_{nv}']) / 1000.0) ** 2
                dhi[nv] += (float(r[f'ic_kg_sup_{nv}']) / 1000.0 - x) ** 2
        fila = {'ambito': 'integral_4g', 'grupo': 'integral_4g', 'periodo': t, 'des_categoria': cat, 'periodo_str': ip['periodo_str'],
                'base_accion_ton': base_t, 'brecha_ton_total': tot, 'brecha_pct': 100.0 * tot / base_t, 'integral_completa': completa,
                'reportable': bool(ip['reportable']) and completa}
        fila.update({f'aporte_pp_{g}': v for g, v in aportes.items()})
        for nv in NIVELES_IC:
            lo, hi = tot - np.sqrt(dlo[nv]), tot + np.sqrt(dhi[nv])
            fila.update({f'ic_ton_inf_{nv}': lo, f'ic_ton_sup_{nv}': hi, f'ic_pct_inf_{nv}': 100.0 * lo / base_t, f'ic_pct_sup_{nv}': 100.0 * hi / base_t,
                         f'significativo_{nv}': bool(lo > 0 or hi < 0)})
        filas.append(fila)
    return pd.DataFrame(filas)


def banda_atribuible(filas_base_cero, nivel=80):
    """Banda ICnivel (en % del propio volumen) por celda x grupo, lista para unir a la acción: (periodo, des_categoria, grupo) -> f_inf, f_sup. Solo estratos aptos."""
    d = pd.DataFrame(filas_base_cero)
    ci, cs = f'ic_pct_inf_{nivel}', f'ic_pct_sup_{nivel}'
    if d.empty or ci not in d.columns:
        return pd.DataFrame(columns=['periodo', 'des_categoria', 'grupo', ci, cs])
    apto = d['apto_atribucion'].fillna(False).astype(bool) if 'apto_atribucion' in d.columns else pd.Series(True, index=d.index)
    d = d.assign(**{ci: d[ci].where(apto), cs: d[cs].where(apto)})
    return d[['periodo', 'des_categoria', 'grupo', ci, cs]]


def atribuir_base_cero(toneladas_actual, ic_inf, ic_sup):
    """
    Atribuible de un cliente base cero con la misma lógica de los antiguos: su crecimiento (infinito) se acota a la banda IC80 de su estrato, con piso en 0.
    El % se expresa sobre su propio volumen actual: crecimiento atribuido = clip(100, f_inf, f_sup) -> el techo de la banda. Sin banda: NaN (no se imputa).
    Devuelve (crec_pct, ton_atrib, sin_banda).
    """
    act = pd.Series(toneladas_actual, dtype=float).reset_index(drop=True)
    lo, hi = pd.Series(ic_inf, dtype=float).reset_index(drop=True), pd.Series(ic_sup, dtype=float).reset_index(drop=True)
    sin_banda = lo.isna() | hi.isna()
    crec = pd.Series(np.clip(100.0, lo.fillna(0), hi.fillna(0)), index=act.index).clip(lower=0.0)
    crec[sin_banda] = np.nan
    return crec.to_numpy(), (act * crec / 100).to_numpy(), (sin_banda & (act > 0)).to_numpy()


SQL_FEC_CREACION = "select cod_cliente_dex, fec_creacion from `acpe-prod-dlk-shrd-gld.delivery_modelo_dimensional.cr_cliente_dex`"


def _clave_cliente(serie):
    """Llave canónica del cliente: texto sin espacios ni ceros a la izquierda (el universo viene como número en CPM y como texto en CPB)."""
    return pd.Series(serie).astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.lstrip('0').to_numpy()


def cargar_fec_creacion(ejecutar, indice, sql=SQL_FEC_CREACION, minimo_cobertura=0.9):
    """
    Fecha de creación por cliente del universo (índice de `df_uni`). La tabla puede traer más de una fila por cliente: se queda con la FECHA MÍNIMA.
    Si la consulta falla, todo cliente base cero cuenta como 'recuperado' (fecha desconocida = recuperado, regla de atribucion.py) y se avisa.
    """
    vacia = pd.Series(pd.NaT, index=indice, name='fec_creacion')
    try:
        d = ejecutar(sql)
    except Exception as e:
        print(f'[AVISO] fec_creacion no disponible ({type(e).__name__}: {str(e)[:120]}): los clientes base cero se tratan como recuperados.')
        return vacia
    d = d.assign(_k=_clave_cliente(d['cod_cliente_dex']), fec_creacion=pd.to_datetime(d['fec_creacion'], errors='coerce'))
    fec = d.dropna(subset=['fec_creacion']).groupby('_k')['fec_creacion'].min()
    out = pd.Series(fec.reindex(_clave_cliente(indice)).to_numpy(), index=indice, name='fec_creacion')
    cob = float(out.notna().mean()) if len(out) else 0.0
    print(f'fec_creacion: {out.notna().sum():,} de {len(out):,} clientes del universo ({100 * cob:.1f}%); duplicados en la tabla: {int(d.duplicated("_k").sum()):,}')
    if cob < minimo_cobertura:
        print(f'[AVISO] cobertura de fec_creacion < {100 * minimo_cobertura:.0f}%: revisar el formato del código de cliente (ceros a la izquierda).')
    return out


# ───────────────────────────── 3) familia cosechas (Champion): estrato base cero por categoría x mes calendario ─────────────────────────────
def brechas_base_cero_cosechas(panel, piv, atributos, fec_creacion, tratados, n_boot=N_BOOT):
    """
    Estrato base cero de Champion (nuevos = no existía hace 12 meses; recuperados = existía y no compró). Una celda por categoría x mes calendario del panel de acción.
      panel: panel YoY de la acción (cod_cliente, des_categoria, periodo, peso_ant, ...). piv: cod_cliente, des_categoria, periodo, peso (kg) de TODA la base.
      atributos: des_oficina / nom_compania / des_segmento_transaccional por cod_cliente. fec_creacion: Serie cod_cliente -> fecha. tratados: clientes de acción (no son control).
    AC = acción con peso_ant == 0 en ese mes; CT = no tratados con base 0 en t-12. Ambos con historia en t-12..t-1 o compra actual (misma población activa que CPB/CPM).
    Devuelve DataFrame con las filas de las celdas (esquema de brechas_base_cero_celda).
    """
    tr = set(tratados)
    filas = []
    for cat, pc in panel.groupby('des_categoria'):
        W = (piv[piv['des_categoria'] == cat].pivot_table(index='cod_cliente', columns='periodo', values='peso', aggfunc='sum').fillna(0.0).clip(lower=0.0))
        for t, pt in pc.groupby('periodo'):
            t = pd.Timestamp(t)
            meses = list(pd.date_range(t - pd.DateOffset(months=12), t - pd.DateOffset(months=1), freq='MS'))
            V = W.reindex(columns=meses + [t], fill_value=0.0)
            hist, actual = V[meses], V[t]
            ac_ids = pd.Index(pt.loc[pt['peso_ant'] == 0, 'cod_cliente'].unique()).intersection(V.index)
            ct_ids = V.index[~V.index.isin(tr) & (hist.iloc[:, 0].to_numpy() == 0)]
            idx = ac_ids.append(ct_ids)
            b0 = pd.DataFrame({'rol': ['AC'] * len(ac_ids) + ['CT'] * len(ct_ids)}, index=idx)
            h = hist.reindex(idx).fillna(0.0)
            b0['actual_kg'] = actual.reindex(idx).fillna(0.0).to_numpy()
            b0['n_meses'] = (h > 0).sum(axis=1).to_numpy()
            b0['peso_12m'] = h.sum(axis=1).to_numpy()
            b0 = b0[(b0['peso_12m'] > 0) | (b0['actual_kg'] > 0)]                         # población activa
            for c in ('des_oficina', 'nom_compania', 'des_segmento_transaccional'):
                b0[c] = atributos[c].reindex(b0.index).to_numpy()
            b0['nuevo'] = marcar_nuevo(fec_creacion.reindex(b0.index).to_numpy(), t - pd.DateOffset(months=12))
            f, _ = brechas_base_cero_celda(t, cat, b0, n_boot=n_boot)
            filas += f
    return pd.DataFrame(filas)


def atribuir_base_cero_panel(panel, filas, niveles=(80, 90, 95)):
    """
    Atribuible de los nuevos (no_existia_periodo_pasado) y reactivados con compra en el panel de acción de Champion: crecimiento = techo de la banda ICnivel de su estrato
    (tipo x categoría x mes), piso 0; sin banda -> NaN. Reemplaza ic_pct_*_<nv>, crec_atrib_<nv>_pct, ton_atrib_<nv> y flg_sin_banda de esas filas y marca flg_base_cero.
    """
    p = panel.copy()
    est = p['flg_estado_yoy']
    m = (est.isin(['no_existia_periodo_pasado', 'reactivado']) & (p['toneladas_actual'] > 0)).to_numpy()
    p['flg_base_cero'] = m
    llave = pd.DataFrame({'periodo': p['periodo'].to_numpy(), 'des_categoria': p['des_categoria'].to_numpy(),
                          'grupo': np.where(est == 'no_existia_periodo_pasado', 'nuevos', 'recuperados')})
    for nv in niveles:
        b = banda_atribuible(filas, nv) if len(filas) else pd.DataFrame(columns=['periodo', 'des_categoria', 'grupo', f'ic_pct_inf_{nv}', f'ic_pct_sup_{nv}'])
        j = llave.merge(b, on=['periodo', 'des_categoria', 'grupo'], how='left')
        lo, hi = j[f'ic_pct_inf_{nv}'].to_numpy(float), j[f'ic_pct_sup_{nv}'].to_numpy(float)
        crec, ton, sb = atribuir_base_cero(p['toneladas_actual'].to_numpy(float), lo, hi)
        for col, val in ((f'ic_pct_inf_{nv}', lo), (f'ic_pct_sup_{nv}', hi), (f'crec_atrib_{nv}_pct', crec), (f'ton_atrib_{nv}', ton)):
            v = p[col].to_numpy(float).copy()
            v[m] = val[m]
            p[col] = v
        if nv == 80:
            p['flg_sin_banda'] = np.where(m, np.isnan(lo) | np.isnan(hi), p['flg_sin_banda'].to_numpy(bool))
    return p
