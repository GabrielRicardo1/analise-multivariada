"""Treino e carga do modelo servido pela API.

O modelo é a rede do projeto 9 com o alvo padronizado, treinada com os 124
meses. Salva dois arquivos: a rede (formato .keras) e um joblib com a ordem
dos atributos, a padronização dos atributos e a do alvo. A ordem fica salva
junto com o modelo, e a API monta a entrada por nome, não pela ordem em que
os campos chegam.
"""

import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import joblib
import numpy as np

PROJETO_9 = Path(__file__).resolve().parent.parent / '09-deep-learning-umidade'
sys.path.append(str(PROJETO_9))
import umidade as um  # noqa: E402

PASTA = Path(__file__).parent / 'modelos'


def treinar_e_salvar(pasta=PASTA, epocas=500, paciencia=30, seed=0):
    df = um.carregar()
    rede = um.Rede(padronizar_alvo=True, epocas=epocas, paciencia=paciencia, seed=seed)
    rede.fit(df[um.ATRIBUTOS], df[um.ALVO])
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    rede.rede_.save(pasta / 'rede.keras')
    joblib.dump({
        'atributos': list(um.ATRIBUTOS),
        'escala_x': rede.escala_x_,
        'media_y': rede.media_y_,
        'desvio_y': rede.desvio_y_,
        'meses_de_treino': len(df),
        'treinado_em': datetime.now().isoformat(timespec='seconds'),
    }, pasta / 'preprocessamento.joblib')
    return rede


class ModeloServido:
    """O que a API usa: carrega os dois arquivos e prevê a partir de uma
    matriz já na ordem de self.atributos."""

    def __init__(self, pasta=PASTA):
        pasta = Path(pasta)
        for nome in ('rede.keras', 'preprocessamento.joblib'):
            if not (pasta / nome).exists():
                raise FileNotFoundError(f'{pasta / nome} não existe; rode python modelo_umidade.py')
        import keras
        self.rede = keras.models.load_model(pasta / 'rede.keras')
        meta = joblib.load(pasta / 'preprocessamento.joblib')
        self.atributos = meta['atributos']
        self.escala_x = meta['escala_x']
        self.media_y = meta['media_y']
        self.desvio_y = meta['desvio_y']
        self.info = {k: meta[k] for k in ('meses_de_treino', 'treinado_em')}

    def prever(self, matriz):
        z = self.rede.predict(self.escala_x.transform(np.asarray(matriz, float)), verbose=0).ravel()
        return z * self.desvio_y + self.media_y


if __name__ == '__main__':
    treinar_e_salvar()
    print('modelo salvo em', PASTA)
