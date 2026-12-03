"""Tipos de cliente (Recurrente / Abandonador / Recuperado) y brechas por grupo con control abierto (opción A)."""
import numpy as np
import pandas as pd
import pytest

from mediciones import tipos_cliente as tc
from mediciones.metodologia.inferencia import bootstrap_por_par


def test_clasificar_tipo():
    t = tc.clasificar_tipo([5, 5, 0, 0, 0], [3, 0, 2, 2, 0], nuevo=[False, False, False, True, False])
    assert t.tolist() == ['recurrente', 'abandonador', 'recuperado', 'nuevo', 'sin_compra']


def _panel(n=80, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({'cosecha_grupo': pd.Timestamp('2026-04-01'), 'des_categoria': 'Galletas', 'mes_rel': 0, 'periodo': pd.Timestamp('2026-04-01'),
                      'par_id': [f'p{i}' for i in range(n)]})
    for lado in ('accion', 'control'):
        pre = rng.uniform(0, 10, n) * (rng.random(n) > 0.1)
        post = rng.uniform(0, 12, n) * (rng.random(n) > 0.25)
        d[f'pre_{lado}'], d[f'post_{lado}'] = pre, post
    d['did_kg'] = (d.post_accion - d.pre_accion) - (d.post_control - d.pre_control)
    return d


def test_los_grupos_suman_exactamente_la_brecha_integral():
    p = tc.agregar_tipos(_panel())
    assert np.allclose(sum(p[f'did_{g}'] for g in tc.GRUPOS), p['did_kg'])
    assert np.isclose(sum(p[f'pre_accion_{g}'] for g in tc.GRUPOS).sum(), p['pre_accion'].sum())


def test_brechas_por_grupo_integral_igual_al_bootstrap_original_y_kg_suma():
    panel = _panel()
    gc = ['cosecha_grupo', 'des_categoria', 'mes_rel']
    res = tc.brechas_por_grupo(panel, gc, bootstrap_por_par)
    base = bootstrap_por_par(panel, gc)
    integral = res[res.grupo == 'integral'].iloc[0]
    assert integral['brecha_kg'] == pytest.approx(base.iloc[0]['brecha_kg']) and integral['brecha_pct'] == pytest.approx(base.iloc[0]['brecha_pct'])
    assert res[res.grupo != 'integral']['brecha_kg'].sum() == pytest.approx(integral['brecha_kg'], abs=0.01)
    assert set(res.grupo) == {'integral', *tc.GRUPOS}


def test_el_control_se_abre_en_los_mismos_grupos():
    p = tc.agregar_tipos(_panel())
    assert set(p['tipo_control']) <= set(tc.TIPOS) and (p['tipo_control'] == 'abandonador').any() and (p['tipo_accion'] == 'recuperado').any()
    # un par con acción recurrente y control abandonador aporta a recurrentes (acción) y a aband_recup (control, con signo opuesto)
    fila = pd.DataFrame({'pre_accion': [4.0], 'post_accion': [6.0], 'pre_control': [5.0], 'post_control': [0.0], 'did_kg': [7.0]})
    f = tc.agregar_tipos(fila).iloc[0]
    assert f['did_recurrentes'] == 2.0 and f['did_aband_recup'] == 5.0 and f['did_recurrentes'] + f['did_aband_recup'] == f['did_kg']
