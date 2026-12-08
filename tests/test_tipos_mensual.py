"""Tipos de cliente de la familia mensual (CPB/CPM): pares recurrentes/abandonadores y estrato base cero (nuevos/recuperados)."""
import numpy as np
import pandas as pd
import pytest

from mediciones import tipos_mensual as tm

T = pd.Timestamp('2026-10-01')


def _panel(n=200, seed=0, p_ab_a=0.05, p_ab_c=0.15):
    rng = np.random.default_rng(seed)
    pre_a, pre_c = rng.gamma(4, 50, n), rng.gamma(4, 50, n)
    post_a = pre_a * rng.normal(1.1, 0.2, n).clip(0.2)
    post_c = pre_c * rng.normal(1.0, 0.2, n).clip(0.2)
    post_a[rng.random(n) < p_ab_a] = 0.0
    post_c[rng.random(n) < p_ab_c] = 0.0
    return pd.DataFrame({'periodo': T, 'periodo_str': '2026-10', 'des_categoria': 'Aceites', 'cod_accion': np.arange(n).astype(str),
                         'pre_accion': pre_a, 'post_accion': post_a, 'pre_control': pre_c, 'post_control': post_c,
                         'did_kg': (post_a - pre_a) - (post_c - pre_c)})


def test_pares_recurrentes_mas_abandonadores_es_el_integral():
    p = tm.agregar_tipos_pares(_panel())
    assert set(p['tipo_accion']) <= {'recurrente', 'abandonador'} and set(p['tipo_control']) <= {'recurrente', 'abandonador'}
    suma = p['did_recurrentes'] + p['did_abandonadores']
    assert np.allclose(suma, p['did_kg'])                       # descomposición aditiva exacta, par por par


def test_pares_brechas_por_tipo_suman_el_integral_y_el_signo_del_abandono():
    res = tm.brechas_pares_por_tipo(_panel(), ['des_categoria', 'periodo_str'])
    assert set(res['grupo']) == {'integral', 'recurrentes', 'abandonadores'}
    f = res.set_index('grupo')
    assert f.loc['integral', 'brecha_pct'] == pytest.approx(f.loc['recurrentes', 'brecha_pct'] + f.loc['abandonadores', 'brecha_pct'], abs=0.02)
    assert f.loc['abandonadores', 'brecha_pct'] > 0             # el control abandona más (15% vs 5%): la acción "pierde menos"
    assert (res['ambito'] == 'pares').all()


def _base0(n_ac=150, n_ct=900, efecto_nuevo=20.0, efecto_rec=0.0, seed=1):
    """Pool base cero sintético: dos tipos, tres oficinas; el piloto suma `efecto_*` kg a la compra media de acción."""
    rng = np.random.default_rng(seed)
    filas = []
    for rol, n in (('AC', n_ac), ('CT', n_ct)):
        for tipo, ef in (('nuevo', efecto_nuevo), ('recuperado', efecto_rec)):
            m = n if tipo == 'recuperado' else n // 2
            of = rng.choice(['LIMA', 'NORTE', 'SUR'], m)
            n_meses = rng.integers(0, 6, m) if tipo == 'recuperado' else np.zeros(m, int)
            base = 30 + 10 * (of == 'LIMA') + 5 * n_meses
            compra = rng.random(m) < 0.6
            y = np.where(compra, rng.gamma(3, base / 3) + (ef if rol == 'AC' else 0.0), 0.0)
            filas.append(pd.DataFrame({'rol': rol, 'nuevo': tipo == 'nuevo', 'des_oficina': of, 'nom_compania': 'DEX1',
                                       'des_segmento_transaccional': 'S1', 'actual_kg': y, 'n_meses': n_meses,
                                       'peso_12m': n_meses * 20.0}))
    return pd.concat(filas, ignore_index=True)


def test_estrato_recupera_el_efecto_y_cubre_el_cero_sin_efecto():
    filas, cli = tm.brechas_base_cero_celda(T, 'Aceites', _base0(n_ac=800, n_ct=4000, efecto_nuevo=20.0, efecto_rec=0.0), n_boot=400)
    f = {r['grupo']: r for r in filas}
    n = f['nuevos']
    assert n['cumple_n_min'] and n['brecha_kg_total'] / n['n_accion_asignados'] == pytest.approx(20.0 * 0.6, abs=4)   # +20 kg a quien compra (60%) = ~12 kg/cliente
    assert n['ic_kg_inf_80'] > 0 and n['significativo_80']
    r = f['recuperados']
    assert r['ic_kg_inf_95'] < 0 < r['ic_kg_sup_95']            # sin efecto: el IC95 cubre el cero
    assert set(cli['grupo']) == {'nuevos', 'recuperados'} and cli['did_kg'].notna().all()


def test_estrato_sin_control_no_inventa_brecha():
    b = _base0()
    b = b[~((b['rol'] == 'CT') & b['nuevo'])]                  # sin ningún control 'nuevo'
    filas, cli = tm.brechas_base_cero_celda(T, 'Aceites', b, n_boot=200)
    n = {r['grupo']: r for r in filas}['nuevos']
    assert not n['cumple_n_min'] and np.isnan(n['ic_pct_inf_80'])
    assert cli[cli['grupo'] == 'nuevos']['did_kg'].isna().all()


def test_estrato_cascada_baja_de_nivel_si_el_estrato_fino_no_tiene_control():
    b = _base0(n_ac=60, n_ct=600)
    extra = b[(b['rol'] == 'AC') & ~b['nuevo']].iloc[:1].copy()
    extra['des_oficina'] = 'ORIENTE'                           # oficina sin control: debe caer a un nivel más grueso
    extra['actual_kg'] = 50.0
    filas, cli = tm.brechas_base_cero_celda(T, 'Aceites', pd.concat([b, extra], ignore_index=True), n_boot=200)
    c = cli[cli['grupo'] == 'recuperados']
    assert c['did_kg'].notna().all() and c['nivel_estrato'].min() < c['nivel_estrato'].max()


def test_estrato_determinista():
    a, _ = tm.brechas_base_cero_celda(T, 'Aceites', _base0(), n_boot=200)
    b, _ = tm.brechas_base_cero_celda(T, 'Aceites', _base0(), n_boot=200)
    assert [r.get('ic_kg_inf_80') for r in a] == [r.get('ic_kg_inf_80') for r in b]


def test_atribuir_base_cero_techo_de_la_banda_con_piso_en_cero():
    act = [100.0, 100.0, 100.0, 100.0]
    crec, ton, sin = tm.atribuir_base_cero(act, [10.0, -30.0, np.nan, 20.0], [40.0, -5.0, np.nan, 150.0])
    assert crec[0] == 40.0 and ton[0] == 40.0                  # techo de la banda
    assert crec[1] == 0.0 and ton[1] == 0.0                    # banda negativa: piso en cero
    assert np.isnan(crec[2]) and sin[2]                        # sin banda: no se imputa
    assert crec[3] == 100.0                                    # nunca más que su propio volumen


def test_marcar_nuevo_misma_regla_que_atribucion():
    f = pd.Series(['2025-12-01', '2025-09-01', None])
    assert list(tm.marcar_nuevo(f, '2025-10-01')) == [True, False, False]       # fecha desconocida = recuperado


def _sim_historia(seed, efecto=0.0, n_ac=500, n_ct=3000):
    """La acción tiene MÁS historia previa que el control y el volumen actual depende de la historia (selección). `efecto` = alza multiplicativa real del piloto."""
    rng = np.random.default_rng(seed)
    filas = []
    for rol, n, lam in (('AC', n_ac, 4.0), ('CT', n_ct, 2.0)):
        nm = np.clip(rng.poisson(lam, n), 0, 11)
        base = 8 + 14 * nm
        y = np.where(rng.random(n) < np.clip(0.15 + 0.1 * nm, 0, 0.95), rng.gamma(3, base / 3), 0.0) * ((1 + efecto) if rol == 'AC' else 1.0)
        filas.append(pd.DataFrame({'rol': rol, 'nuevo': False, 'des_oficina': rng.choice(['LIMA', 'NORTE', 'SUR'], n), 'nom_compania': rng.choice(['D1', 'D2', 'D3', 'D4'], n),
                                   'des_segmento_transaccional': rng.choice(['S1', 'S2'], n), 'actual_kg': y, 'n_meses': nm, 'peso_12m': nm * 30.0 * rng.lognormal(0, .4, n)}))
    return pd.concat(filas, ignore_index=True)


def _rec(efecto, semillas=range(6)):
    out = []
    for s in semillas:
        f, _ = tm.brechas_base_cero_celda(T, 'X', _sim_historia(s, efecto), n_boot=200)
        out.append({r['grupo']: r for r in f}['recuperados'])
    return out


def test_estrato_no_inventa_brecha_cuando_la_accion_solo_tiene_mas_historia():
    """Sin efecto del piloto, una acción con más historia previa NO debe salir con brecha (antes: ~+12 % con IC que excluía el cero)."""
    r = _rec(0.0)
    assert abs(np.mean([x['brecha_pct'] for x in r])) < 4.0
    assert np.mean([x['ic_pct_inf_80'] <= 0 <= x['ic_pct_sup_80'] for x in r]) >= 0.6            # el IC80 cubre el cero en la mayoría (nominal 80 %)
    assert all(x['pct_sin_soporte'] > 0 for x in r)                                               # la historia sin control comparable se excluye y se reporta


def test_estrato_recupera_el_efecto_con_selector_de_historia():
    r = _rec(0.25)
    assert np.mean([x['brecha_pct'] for x in r]) == pytest.approx(100 * 0.25 / 1.25, abs=4.0)     # fracción del volumen de acción atribuible: 0.25/1.25 = 20 %


def test_banda_sin_control_de_su_historia_queda_sin_soporte_y_sin_brecha_inventada():
    b = _sim_historia(1, 0.0, n_ac=200, n_ct=400)
    b.loc[(b['rol'] == 'CT') & (b['n_meses'] >= 6), 'n_meses'] = 0       # el control no tiene a nadie con historia larga
    f, cli = tm.brechas_base_cero_celda(T, 'X', b, n_boot=100)
    c = cli[cli['grupo'] == 'recuperados']
    assert c['did_kg'].isna().any() and c['did_kg'].notna().any()          # una parte de la acción queda sin control comparable (NaN), el resto se compara
    assert {r['grupo']: r for r in f}['recuperados']['pct_sin_soporte'] > 0


def test_banda_atribuible_solo_si_el_estrato_es_apto():
    filas = [{'periodo': T, 'des_categoria': 'X', 'grupo': 'nuevos', 'ic_pct_inf_80': 10.0, 'ic_pct_sup_80': 40.0, 'apto_atribucion': True},
             {'periodo': T, 'des_categoria': 'X', 'grupo': 'recuperados', 'ic_pct_inf_80': 10.0, 'ic_pct_sup_80': 40.0, 'apto_atribucion': False}]
    b = tm.banda_atribuible(filas).set_index('grupo')
    assert b.loc['nuevos', 'ic_pct_sup_80'] == 40.0 and np.isnan(b.loc['recuperados', 'ic_pct_sup_80'])


def _fila_pares(g, ton, base_kg=10.0, n=1000, reportable=True):
    f = {'ambito': 'pares', 'grupo': g, 'periodo': T, 'des_categoria': 'X', 'periodo_str': T.strftime('%Y-%m'), 'n_pares': n, 'base_accion_kg': base_kg,
         'brecha_ton_pares': ton, 'reportable': reportable}
    for nv in (80, 90, 95):
        f[f'ic_ton_pares_inf_{nv}'] = ton - 0.3
        f[f'ic_ton_pares_sup_{nv}'] = ton + 0.3
    return f


def _fila_b0(g, kg, apto=True):
    f = {'ambito': 'base_cero', 'grupo': g, 'periodo': T, 'des_categoria': 'X', 'periodo_str': T.strftime('%Y-%m'), 'brecha_kg_total': kg, 'apto_atribucion': apto}
    for nv in (80, 90, 95):
        f[f'ic_kg_inf_{nv}'] = kg - 400
        f[f'ic_kg_sup_{nv}'] = kg + 400
    return f


def test_integral_cuatro_grupos_suma_aportes_y_combina_ic():
    g = pd.DataFrame([_fila_pares('integral', 1.0), _fila_pares('recurrentes', 1.2), _fila_pares('abandonadores', -0.2), _fila_b0('nuevos', 500.0), _fila_b0('recuperados', 1500.0)])
    r = tm.integral_cuatro_grupos(g).iloc[0]                                  # base = 10 kg x 1000 = 10 t
    assert r['brecha_ton_total'] == pytest.approx(1.0 + 0.5 + 1.5)
    assert r['brecha_pct'] == pytest.approx(30.0)
    assert r['aporte_pp_recurrentes'] + r['aporte_pp_abandonadores'] + r['aporte_pp_nuevos'] + r['aporte_pp_recuperados'] == pytest.approx(r['brecha_pct'])
    assert r['ic_ton_sup_80'] - r['brecha_ton_total'] == pytest.approx(np.sqrt(0.3 ** 2 + 0.4 ** 2 + 0.4 ** 2))
    assert r['integral_completa'] and r['reportable']


def test_integral_cuatro_grupos_no_imputa_grupo_no_apto():
    g = pd.DataFrame([_fila_pares('integral', 1.0), _fila_pares('recurrentes', 1.0), _fila_pares('abandonadores', 0.0), _fila_b0('nuevos', 500.0, apto=False), _fila_b0('recuperados', 1500.0)])
    r = tm.integral_cuatro_grupos(g).iloc[0]
    assert r['brecha_ton_total'] == pytest.approx(2.5) and np.isnan(r['aporte_pp_nuevos'])
    assert not r['integral_completa'] and not r['reportable']


def _champion_sintetico(efecto, seed=0, n_ac=400, n_ct=3000):
    """Champion mínimo: clientes de acción y control, 24 meses; los nuevos/reactivados de acción compran de más en `efecto`."""
    rng = np.random.default_rng(seed)
    meses = pd.date_range('2025-01-01', '2026-10-01', freq='MS')
    t = pd.Timestamp('2026-10-01')
    filas, fec = [], {}
    for pref, n, trat in (('A', n_ac, True), ('C', n_ct, False)):
        for i in range(n):
            cid = f'{pref}{i:05d}'
            tipo = rng.choice(['rec', 'nuevo', 'react'], p=[.5, .25, .25])
            fec[cid] = pd.Timestamp('2026-02-15') if tipo == 'nuevo' else pd.Timestamp('2020-01-01')
            ini = 14 if tipo in ('nuevo', 'react') else 0                     # base 0 en t-12 para nuevos/reactivados
            ini = 14 if tipo == 'nuevo' else (10 if tipo == 'react' else 0)
            for k, m in enumerate(meses):
                if tipo == 'react' and k < 10 and m != pd.Timestamp('2025-10-01'):
                    comp = (k % 3 == 0) and k > 3                              # reactivado: algo de historia previa, base (t-12=2025-10) = 0
                elif tipo == 'nuevo' and k < 14:
                    comp = False
                else:
                    comp = rng.random() < .6
                if m == pd.Timestamp('2025-10-01') and tipo != 'rec':
                    comp = False
                v = rng.gamma(3, 10) if comp else 0.0
                if trat and m == t and tipo != 'rec' and v > 0:
                    v *= (1 + efecto)
                filas.append((cid, 'Galletas', m, v))
    piv = pd.DataFrame(filas, columns=['cod_cliente', 'des_categoria', 'periodo', 'peso'])
    ac = [c for c in fec if c.startswith('A')]
    W = piv[piv['cod_cliente'].isin(ac)].set_index(['cod_cliente', 'periodo'])['peso'].unstack()
    panel = pd.DataFrame({'cod_cliente': ac, 'des_categoria': 'Galletas', 'periodo': t, 'peso_ant': W[pd.Timestamp('2025-10-01')].reindex(ac).to_numpy(),
                          'peso': W[t].reindex(ac).to_numpy()})
    panel['toneladas_actual'] = panel['peso'] / 1000
    est = np.select([(panel['peso_ant'] == 0) & (panel['peso'] > 0) & (pd.Series([fec[c] for c in panel['cod_cliente']]) > pd.Timestamp('2025-10-01')).to_numpy(),
                     (panel['peso_ant'] == 0) & (panel['peso'] > 0), (panel['peso_ant'] == 0)],
                    ['no_existia_periodo_pasado', 'reactivado', 'sin_compra_ambos'], 'normal')
    panel['flg_estado_yoy'] = est
    panel['flg_sin_banda'] = True
    for nv in (80, 90, 95):
        for c in (f'ic_pct_inf_{nv}', f'ic_pct_sup_{nv}', f'crec_atrib_{nv}_pct', f'ton_atrib_{nv}'):
            panel[c] = np.nan
    atr = pd.DataFrame({'des_oficina': 'LIMA', 'nom_compania': 'D1', 'des_segmento_transaccional': 'S1'}, index=list(fec))
    return panel, piv, atr, pd.Series(fec), ac


def test_champion_base_cero_efecto_cero_no_inventa_brecha_y_atribuye_menos_que_el_100pct():
    panel, piv, atr, fec, ac = _champion_sintetico(0.0)
    f = tm.brechas_base_cero_cosechas(panel, piv, atr, fec, ac, n_boot=100)
    assert set(f['grupo']) == {'nuevos', 'recuperados'}
    p2 = tm.atribuir_base_cero_panel(panel, f)
    m = p2['flg_base_cero']
    assert m.sum() > 0 and set(p2.loc[m, 'flg_estado_yoy']) <= {'no_existia_periodo_pasado', 'reactivado'}
    ton_act = p2.loc[m, 'toneladas_actual']
    ton_at = p2.loc[m, 'ton_atrib_80']
    assert (ton_at.isna() | ((ton_at >= 0) & (ton_at <= ton_act + 1e-12))).all()
    assert ton_at.sum() < 0.6 * ton_act.sum()                                  # sin efecto real, el atribuible es una fracción chica (techo del IC80), no el 100 %
    assert not p2.loc[~m, 'flg_base_cero'].any()


def test_champion_base_cero_recupera_efecto_real():
    panel, piv, atr, fec, ac = _champion_sintetico(0.5, seed=3, n_ac=500)
    f = tm.brechas_base_cero_cosechas(panel, piv, atr, fec, ac, n_boot=150).set_index('grupo')
    assert (f['brecha_pct'] > 15).all()                                        # efecto +50 % sobre el contrafactual => ~33 % del volumen de acción


def test_base_cero_devuelve_tabla_por_cliente_con_oficina_y_cod_cliente():
    b = _sim_historia(2, 0.2, n_ac=200, n_ct=800)
    b.index = [f'C{i:05d}' for i in range(len(b))]
    _, cli = tm.brechas_base_cero_celda(T, 'X', b, n_boot=50)
    assert set(tm.COLS_CLIENTE_BASE_CERO) <= set(cli.columns)
    assert cli['cod_cliente'].str.startswith('C').all() and set(cli['grupo']) <= {'nuevos', 'recuperados'}
    assert cli['des_oficina'].notna().all() and (cli['did_kg'].notna().sum() > 0)
