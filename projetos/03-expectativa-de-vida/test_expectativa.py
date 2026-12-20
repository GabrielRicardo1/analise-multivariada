import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

import expectativa as ex


@pytest.fixture(scope='module')
def base():
    return ex.carregar()


def test_carregar_nomes_do_curso(base):
    assert base.shape == (2938, 19)
    assert set(ex.VARIAVEIS_CURSO) - {'lifestyle'} <= set(base.columns)


def test_limpeza_do_curso_reproduz_o_material(base):
    # números do notebook do curso: 2044 linhas depois do IQR, 2023 no fim
    assert ex.filtro_iqr(base, ['population', 'hepatitisB', 'gdp', 'total_expenditure', 'alcohol', 'school']).sum() == 2044
    d = ex.preparar_curso(base)
    assert len(d) == 2023
    X, y = d[ex.VARIAVEIS_CURSO].values, d['life_expectancy'].values
    xt, xs, yt, ys = train_test_split(X, y, test_size=0.2, random_state=0)
    m = make_pipeline(StandardScaler(), LinearRegression()).fit(xt, yt)
    assert ex.metricas(ys, m.predict(xs))['r2'] == pytest.approx(0.7895, abs=1e-4)


def test_fora_da_escala_pega_digito_perdido(base):
    br = base['country'] == 'Brazil'
    marcado = pd.Series(ex.fora_da_escala(base, 'adult_mortality')[br].to_numpy(), index=base.loc[br, 'year'])
    assert marcado[2004] and marcado.sum() == 1
    imc = pd.Series(ex.fora_da_escala(base, 'bmi')[br].to_numpy(), index=base.loc[br, 'year'])
    assert imc[2008] and imc.sum() == 1


def test_limpar_nao_apaga_linha_com_alvo(base):
    d, trocas = ex.limpar(base)
    assert len(d) == base['life_expectancy'].notna().sum()
    assert not (d['alcohol'] <= 0.01).any()
    assert not (d['school'] == 0).any()
    br = d[(d['country'] == 'Brazil') & (d['year'] == 2004)]
    assert br['adult_mortality'].isna().all()
    assert trocas['alcohol'] > 0


def test_dividir_por_pais_sem_mistura(base):
    d, _ = ex.limpar(base)
    tr, te = ex.dividir_por_pais(d)
    assert not set(d.loc[tr, 'country']) & set(d.loc[te, 'country'])
    assert len(tr) + len(te) == len(d)


def test_vif_bate_com_statsmodels():
    rng = np.random.default_rng(1)
    a = rng.normal(size=300)
    df = pd.DataFrame({'a': a, 'b': a + rng.normal(0, 0.5, 300), 'c': rng.normal(size=300)})
    X = sm.add_constant(df).to_numpy()
    esperado = [variance_inflation_factor(X, j) for j in range(1, 4)]
    assert np.allclose(ex.vif(df).to_numpy(), esperado)


def test_log_hiv_mexe_so_no_hiv():
    df = pd.DataFrame({c: [1.0, 2.0] for c in ex.VARIAVEIS_CURSO})
    df['hiv'] = [0.1, np.e]
    saida = ex.log_hiv().fit_transform(df)
    nomes = list(ex.log_hiv().fit(df).get_feature_names_out())
    assert saida[:, nomes.index('hiv')] == pytest.approx([np.log(0.1), 1.0])
    assert saida[:, nomes.index('school')] == pytest.approx([1.0, 2.0])


def test_selecao_por_correlacao():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({'forte': rng.normal(size=500), 'ruido': rng.normal(size=500)})
    y = 2 * X['forte'] + rng.normal(0, 0.5, 500)
    sel = ex.SelecaoPorCorrelacao(0.3).fit(X, y)
    assert sel.colunas_ == ['forte']
    assert list(sel.transform(X).columns) == ['forte']


def test_fora_do_dominio():
    treino = pd.DataFrame({'x': np.arange(1, 101, dtype=float)})
    r = ex.fora_do_dominio(pd.DataFrame({'x': [50.0, 0.5]}), treino)
    assert list(r['fora']) == [False, True]
    assert r['percentil'].iloc[0] == pytest.approx(49)
