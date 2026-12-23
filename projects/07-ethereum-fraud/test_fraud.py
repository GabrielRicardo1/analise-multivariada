import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import recall_score, roc_auc_score

import fraude as fr


@pytest.fixture(scope='module')
def df():
    return fr.carregar()


def test_colunas_normalizadas_e_nova_conta_compativel(df):
    cols = fr.atributos(df)
    assert len(cols) == 38
    assert all(c == c.strip().lower() for c in df.columns)
    assert set(fr.carregar_nova_conta().columns) == set(cols)


def test_origem_erc20_separa_as_classes(df):
    tabela = pd.crosstab(fr.origem_erc20(df), df['flag'])
    assert tabela.loc['ausente', 0] == 0 and tabela.loc['ausente', 1] == 829
    assert tabela.loc['zero', 1] == 0 and tabela.loc['zero', 0] == 4399


def test_grupos_juntam_copias_e_enderecos():
    d = pd.DataFrame({
        'address': ['a', 'b', 'c', 'a', 'd'],
        'x': [1.0, 2.0, 1.0, 9.0, 3.0],
    })
    g = fr.grupos(d, ['x'])
    # a e c são cópias (x = 1); a se repete na linha 3: as três no mesmo grupo
    assert g[0] == g[2] == g[3]
    assert len({g[0], g[1], g[4]}) == 3


def test_grupos_da_base(df):
    g = fr.grupos(df, fr.atributos(df))
    assert len(np.unique(g)) < len(df)
    # nenhum endereço repetido fica em dois grupos
    assert pd.Series(g).groupby(df['address'].to_numpy()).nunique().max() == 1


def test_erc20_ausente_vira_zero():
    X = pd.DataFrame({'sent tnx': [1, np.nan], 'total erc20 tnxs': [np.nan, 2.0], 'erc20 max val rec': [np.nan, 1.0]})
    t = fr.ERC20AusenteComoZero().fit(X).transform(X)
    assert t['total erc20 tnxs'].tolist() == [0, 2] and t['erc20 max val rec'].tolist() == [0, 1]
    assert np.isnan(t['sent tnx'].iloc[1])  # fora do bloco ERC20 o vazio continua vazio


def test_auc_de_previsao_dura_e_media_de_sensibilidade_e_especificidade():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    pred = np.where(rng.random(300) < 0.8, y, 1 - y)
    media = (recall_score(y, pred) + recall_score(y, pred, pos_label=0)) / 2
    assert roc_auc_score(y, pred) == pytest.approx(media)


def test_limiar_por_recall():
    y = np.array([0, 0, 1, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    assert fr.limiar_por_recall(y, p, 2 / 3) == pytest.approx(0.8)
    assert fr.limiar_por_recall(y, p, 1.0) == pytest.approx(0.3)


def test_pipeline_treina_e_preve(df):
    amostra = df.sample(600, random_state=0)
    cols = fr.atributos(df)
    m = fr.montar_modelo(cols, n_estimators=20).fit(amostra, amostra['flag'])
    p = m.predict_proba(fr.carregar_nova_conta())[:, 1]
    assert p.shape == (1,) and 0 <= p[0] <= 1
