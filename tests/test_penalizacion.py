"""Penalización de Inka Chips: crecimiento natural de las codis, pesos, reparto y topes."""
import pandas as pd
import pytest

from mediciones import penalizacion as pen


def _codis(filas):
    return pd.DataFrame(filas, columns=['ciudad', 'periodo', 'toneladas']).assign(periodo=lambda d: pd.to_datetime(d['periodo']))


def _ton(filas):
    d = pd.DataFrame(filas, columns=['cod_cliente', 'nom_compania', 'periodo', 'toneladas_actual', 'valor_atribuible'])
    return d.assign(cod_cliente_dex=d['cod_cliente'], des_categoria='Snacks', periodo=pd.to_datetime(d['periodo']))


MAPA = {'DEX A': 'LIMA', 'DISTRIBUIDORA DORA (LIMA)': 'LIMA', 'DEX B': 'AREQUIPA'}


def test_crecimiento_promedio_solo_meses_con_dato_en_ambos_anios_y_piso_cero():
    c = _codis([('LIMA', '2025-01-01', 100), ('LIMA', '2026-01-01', 110), ('LIMA', '2025-02-01', 100), ('LIMA', '2026-02-01', 130),
                ('LIMA', '2025-03-01', 100),                                   # sin 2026: no cuenta
                ('AREQUIPA', '2025-01-01', 50), ('AREQUIPA', '2026-01-01', 40)])
    g = pen.crecimiento_por_ciudad(c, '2026-03-01').set_index('ciudad')
    assert g.loc['LIMA', 'crecimiento_ton'] == pytest.approx(20) and g.loc['LIMA', 'n_meses'] == 2
    assert g.loc['AREQUIPA', 'crecimiento_ton'] == 0                           # mercado cae: no se penaliza


def test_la_tasa_cambia_con_el_cierre():
    c = _codis([('LIMA', '2025-01-01', 100), ('LIMA', '2026-01-01', 110), ('LIMA', '2025-02-01', 100), ('LIMA', '2026-02-01', 130)])
    assert pen.crecimiento_por_ciudad(c, '2026-01-01').iloc[0]['crecimiento_ton'] == 10
    assert pen.crecimiento_por_ciudad(c, '2026-02-01').iloc[0]['crecimiento_ton'] == 20


def test_reparto_por_participacion_y_suma_de_la_dex():
    c = _codis([('LIMA', '2025-01-01', 100), ('LIMA', '2026-01-01', 120)])      # t = 20
    ton = _ton([('1', 'DEX A', '2026-01-01', 3, 2), ('2', 'DEX A', '2026-01-01', 1, 1)])   # DEX = 4 t de 120 de codis
    d = pen.calcular_penalizacion(ton, c, '2026-01-01', MAPA).set_index('cod_cliente')
    assert d['peso_dex'].iloc[0] == pytest.approx(4 / 120)
    assert d['ton_a_quitar'].sum() == pytest.approx(20 * 4 / 120)               # t x peso de la DEX
    assert d.loc['1', 'ton_a_quitar'] == pytest.approx(20 * 3 / 120)
    assert d.loc['1', 'valor_atribuible_penalizado'] == pytest.approx(2 - 20 * 3 / 120)
    assert (d['valor_atribuible'] == pd.Series({'1': 2, '2': 1})).all()         # el incremental no se toca


def test_atipana_y_dora_son_una_sola_dex_y_la_penalizacion_no_supera_el_crecimiento():
    c = _codis([('LIMA', '2025-01-01', 10), ('LIMA', '2026-01-01', 20)])        # t = 10, codis = 20
    ton = _ton([('1', 'DISTRIBUIDORA DORA (LIMA)', '2026-01-01', 15, 5), ('2', 'DEX A', '2026-01-01', 15, 5)])   # Inka (30) > codis (20)
    d = pen.calcular_penalizacion(ton, c, '2026-01-01', MAPA)
    assert d['ton_a_quitar'].sum() == pytest.approx(10)                         # topado: nunca más que t


def test_mes_sin_venta_de_codis_no_penaliza_y_dex_sin_ciudad_falla():
    c = _codis([('LIMA', '2025-01-01', 100), ('LIMA', '2026-01-01', 120)])
    ton = _ton([('1', 'DEX A', '2026-02-01', 3, 2)])
    d = pen.calcular_penalizacion(ton, c, '2026-02-01', MAPA)
    assert d['ton_a_quitar'].iloc[0] == 0 and d['peso_dex'].iloc[0] == 0
    with pytest.raises(ValueError, match='sin ciudad'):
        pen.calcular_penalizacion(_ton([('1', 'DEX X', '2026-01-01', 3, 2)]), c, '2026-01-01', MAPA)


def test_leer_codis_y_equivalencias(tmp_path):
    f = tmp_path / 'c.xlsx'
    pd.DataFrame({'Ciudad': ['Lima', 'Callao', 'Lima'], 'Mes': ['2026-01-15', '2026-01-02', '2025-01-01'], 'Toneladas': [10, 5, 7]}).to_excel(f, index=False)
    d = pen.leer_codis(f, {'CALLAO': 'LIMA'})
    assert len(d) == 2 and d.loc[d['periodo'] == '2026-01-01', 'toneladas'].iloc[0] == 15


def test_armar_para_carga_sin_excel_avisa(tmp_path):
    out, av = pen.armar_para_carga(None, _ton([('1', 'DEX A', '2026-01-01', 1, 1)]), tmp_path, '2026-01-01')
    assert out.empty and 'data_codis' in av[0]


def test_armar_para_carga_combina_publicado_y_nuevo_y_solo_inka(tmp_path):
    (tmp_path / 'data' / 'surtido_motor').mkdir(parents=True)
    (tmp_path / 'config').mkdir()
    (tmp_path / 'config' / 'dex_ciudad.yaml').write_text('dex_ciudad:\n  "DEX A": LIMA\nciudades_equivalentes:\n  CALLAO: LIMA\n', encoding='utf-8')
    pd.DataFrame({'ciudad': ['LIMA'] * 4, 'periodo': ['2025-01-01', '2026-01-01', '2025-02-01', '2026-02-01'], 'toneladas': [100, 120, 100, 140]}
                 ).to_excel(tmp_path / 'data' / 'surtido_motor' / 'data_codis.xlsx', index=False)
    est = pen.ESTADO_INKA
    pub = _ton([('1', 'DEX A', '2026-01-01', 4, 2)]).assign(flg_estado_yoy=est)
    nuevo = pd.concat([_ton([('1', 'DEX A', '2026-02-01', 5, 3)]).assign(flg_estado_yoy=est),
                       _ton([('9', 'DEX A', '2026-02-01', 50, 9)]).assign(flg_estado_yoy='normal')])      # no es Inka: se ignora
    out, av = pen.armar_para_carga(pub, nuevo, tmp_path, '2026-02-01')
    assert sorted(out['cod_cliente']) == ['1', '1'] and sorted(out['periodo'].astype(str)) == ['2026-01-01', '2026-02-01']
    assert out['crecimiento_ciudad_ton'].iloc[0] == pytest.approx(30) and av == [] and (out['programa'] == 'surtido_motor').all()


def test_leer_codis_formato_real_provincia_volumen_tn(tmp_path):
    f = tmp_path / 'c.xlsx'
    pd.DataFrame({'Periodo': [202601, 202601, 202501], 'Distribuidor': ['a', 'b', 'a'], 'Provincia': ['Huáncayo', 'HUANCAYO', 'Callao'],
                  'Volumen (Tn)': [1.5, 2.0, 4.0]}).to_excel(f, index=False)
    d = pen.leer_codis(f, {'CALLAO': 'LIMA'}).set_index(['ciudad', 'periodo'])['toneladas']
    assert d[('HUANCAYO', pd.Timestamp('2026-01-01'))] == 3.5 and d[('LIMA', pd.Timestamp('2025-01-01'))] == 4.0


def test_unir_a_ton_agrega_penalizado_y_deja_igual_lo_no_penalizado():
    ton = _ton([('1', 'DEX A', '2026-01-01', 3, 2), ('2', 'DEX A', '2026-01-01', 1, 1), ('3', 'DEX A', '2026-02-01', 1, 5)])
    pn = pd.DataFrame({'cod_cliente': ['1'], 'des_categoria': ['Snacks'], 'periodo': [pd.Timestamp('2026-01-01').date()], 'ton_a_quitar': [0.5]})
    out = pen.unir_a_ton(ton, pn).set_index('cod_cliente')
    assert out.loc['1', 'valor_atribuible_penalizado'] == 1.5 and out.loc['2', 'valor_atribuible_penalizado'] == 1 and out.loc['3', 'valor_atribuible_penalizado'] == 5
    assert pen.unir_a_ton(ton, None)['valor_atribuible_penalizado'].tolist() == [2, 1, 5]


def test_hoja_toneladas_trae_las_columnas_penalizadas_junto_a_valor_atribuible():
    from mediciones.salidas import _agregar_penalizacion
    t = _ton([('1', 'DEX A', '2026-01-01', 3, 2), ('2', 'DEX A', '2026-01-01', 1, 1)])[['cod_cliente', 'des_categoria', 'periodo', 'valor_atribuible', 'toneladas_actual']]
    pn = pd.DataFrame({'cod_cliente': ['1'], 'des_categoria': ['Snacks'], 'periodo': [pd.Timestamp('2026-01-01').date()], 'ton_a_quitar': [0.5]})
    out = _agregar_penalizacion({'Toneladas': t}, pn)['Toneladas']
    assert list(out.columns)[:5] == ['cod_cliente', 'des_categoria', 'periodo', 'valor_atribuible', 'ton_a_quitar'] and out['valor_atribuible_penalizado'].tolist() == [1.5, 1.0]
    assert _agregar_penalizacion({'Toneladas': t}, None)['Toneladas'].equals(t)


def test_ninguna_referencia_al_nombre_antiguo_de_la_columna():
    from pathlib import Path
    raiz = Path(__file__).resolve().parents[1]
    restos = [str(f) for f in list((raiz / 'src').rglob('*.py')) + [raiz / 'sql' / 'ddl_mediciones.sql'] if 'valor_atribuible_neto' in f.read_text(encoding='utf-8')]
    assert restos == []
