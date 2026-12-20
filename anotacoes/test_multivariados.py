import numpy as np
import pandas as pd
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats import multivariate as sm_multi

import multivariados as mv
from multivariados import (box_m, hotelling_t2, lda, manova, manova_permutacao,
                           mardia)

NOMES_SM = {'Wilks': "Wilks' lambda", 'Pillai': "Pillai's trace",
            'Hotelling-Lawley': 'Hotelling-Lawley trace', 'Roy': "Roy's greatest root"}


@pytest.fixture
def dados_curso():
    """Os mesmos dados sintéticos da aula de MANOVA."""
    np.random.seed(0)
    grupo = np.repeat(['A', 'B', 'C'], 20)
    dv1 = np.random.normal(0, 1, 60) + (grupo == 'B') * 1 + (grupo == 'C') * 2
    dv2 = np.random.normal(0, 1, 60) + (grupo == 'B') * 1.5 + (grupo == 'C') * -1
    x = np.random.default_rng(1).normal(size=60)
    return pd.DataFrame({'Grupo': grupo, 'DV1': dv1 + 0.5 * x, 'DV2': dv2, 'x': x})


def comparar(meu, tabela_sm):
    tab = meu.tabela()
    for nome, nome_sm in NOMES_SM.items():
        linha = tabela_sm.loc[nome_sm]
        assert tab.loc[nome, 'valor'] == pytest.approx(linha['Value'], rel=1e-8)
        assert tab.loc[nome, 'F'] == pytest.approx(linha['F Value'], rel=1e-8)
        assert tab.loc[nome, 'gl den'] == pytest.approx(linha['Den DF'], rel=1e-8)
        assert tab.loc[nome, 'p-valor'] == pytest.approx(linha['Pr > F'], rel=1e-6)


def test_manova_igual_statsmodels(dados_curso):
    sm = MANOVA.from_formula('DV1 + DV2 ~ Grupo', data=dados_curso).mv_test()
    comparar(manova(dados_curso[['DV1', 'DV2']], dados_curso['Grupo']),
             sm.results['Grupo']['stat'])


def test_mancova_igual_statsmodels(dados_curso):
    sm = MANOVA.from_formula('DV1 + DV2 ~ Grupo + x', data=dados_curso).mv_test()
    meu = manova(dados_curso[['DV1', 'DV2']], dados_curso['Grupo'], covariaveis=dados_curso['x'])
    comparar(meu, sm.results['Grupo']['stat'])


def test_intercepto_e_media_do_grupo_de_referencia(dados_curso):
    """O teste do intercepto na saída do statsmodels testa se a média do
    grupo A (a referência) é zero."""
    Y = dados_curso[['DV1', 'DV2']].to_numpy()
    d = pd.get_dummies(dados_curso['Grupo'], drop_first=True).to_numpy(float)
    meu = mv.teste_linear(Y, np.column_stack([np.ones(60), d]), d)
    sm = MANOVA.from_formula('DV1 + DV2 ~ Grupo', data=dados_curso).mv_test()
    comparar(meu, sm.results['Intercept']['stat'])


def test_hotelling_igual_statsmodels_e_manova():
    rng = np.random.default_rng(3)
    x = rng.multivariate_normal([0, 0, 0], np.eye(3), 30)
    y = rng.multivariate_normal([0.3, 0, -0.2], np.eye(3), 40)
    meu = hotelling_t2(x, y)
    sm = sm_multi.test_mvmean_2indep(x, y)
    assert meu['F'] == pytest.approx(sm.statistic)
    assert meu['p'] == pytest.approx(sm.pvalue)
    # com dois grupos, T² = (n1 + n2 - 2) x traço de Hotelling-Lawley
    m = manova(np.vstack([x, y]), [0] * 30 + [1] * 40)
    assert meu['T2'] == pytest.approx(68 * m.hotelling_lawley)
    assert meu['p'] == pytest.approx(m.tabela().loc['Wilks', 'p-valor'])


def test_hotelling_com_uma_variavel_e_o_t_ao_quadrado():
    from scipy import stats
    rng = np.random.default_rng(4)
    x, y = rng.normal(0, 1, (25, 1)), rng.normal(0.5, 1, (35, 1))
    t = stats.ttest_ind(x[:, 0], y[:, 0])
    assert hotelling_t2(x, y)['T2'] == pytest.approx(t.statistic**2)
    assert hotelling_t2(x, y)['p'] == pytest.approx(t.pvalue)


def test_lda_mesmos_autovalores_da_manova(dados_curso):
    X, y = dados_curso[['DV1', 'DV2']], dados_curso['Grupo']
    autovalores, vetores = lda(X, y)
    assert autovalores == pytest.approx(manova(X, y).autovalores)
    sk = LinearDiscriminantAnalysis().fit(X, y)
    assert autovalores / autovalores.sum() == pytest.approx(sk.explained_variance_ratio_)
    # mesmas direções, a menos de sinal e escala
    meus = (X.to_numpy() - X.to_numpy().mean(0)) @ vetores
    for j in range(2):
        r = np.corrcoef(meus[:, j], sk.transform(X)[:, j])[0, 1]
        assert abs(r) == pytest.approx(1)


def test_box_m():
    rng = np.random.default_rng(5)
    g = np.repeat([0, 1, 2], 300)
    iguais = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 900)
    assert box_m(iguais, g)['p'] > 0.01
    diferentes = iguais * np.where(g == 2, 3, 1)[:, None]
    assert box_m(diferentes, g)['p'] < 1e-10


def test_mardia():
    rng = np.random.default_rng(6)
    normal = rng.multivariate_normal([0, 0, 0], np.eye(3), 2000)
    r = mardia(normal)
    assert r['p_assimetria'] > 0.01 and r['p_curtose'] > 0.01
    assert r['curtose'] == pytest.approx(15, abs=0.5)
    cauda = rng.standard_t(3, size=(2000, 3))
    assert mardia(cauda)['p_curtose'] < 1e-6


def test_permutacao_sem_efeito_nao_rejeita():
    rng = np.random.default_rng(7)
    Y = rng.normal(size=(60, 2))
    _, p = manova_permutacao(Y, np.repeat([0, 1, 2], 20), n_perm=300)
    assert p > 0.05
