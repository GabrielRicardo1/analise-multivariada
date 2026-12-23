"""Training and loading of the model served by the API.

The model is the project 9 network with the standardized target, trained on
all 124 months. It saves two files: the network (.keras format) and a joblib
with the feature order, the feature scaling and the target scaling. The order
is saved together with the model, and the API builds the input by name, not by
the order in which the fields arrive.
"""

import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import joblib
import numpy as np

PROJECT_9 = Path(__file__).resolve().parent.parent / '09-deep-learning-humidity'
sys.path.append(str(PROJECT_9))
import humidity as um  # noqa: E402

MODEL_DIR = Path(__file__).parent / 'models'


def train_and_save(model_dir=MODEL_DIR, epochs=500, patience=30, seed=0):
    df = um.load()
    network = um.Network(standardize_target=True, epochs=epochs, patience=patience, seed=seed)
    network.fit(df[um.FEATURES], df[um.TARGET])
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    network.network_.save(model_dir / 'rede.keras')
    joblib.dump({
        'features': list(um.FEATURES),
        'x_scaler': network.x_scaler_,
        'y_mean': network.y_mean_,
        'y_std': network.y_std_,
        # these two keys go out as-is in the /saude response
        'meses_de_treino': len(df),
        'treinado_em': datetime.now().isoformat(timespec='seconds'),
    }, model_dir / 'preprocessamento.joblib')
    return network


class ServedModel:
    """What the API uses: loads the two files and predicts from a matrix
    already in the order of self.features."""

    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        for name in ('rede.keras', 'preprocessamento.joblib'):
            if not (model_dir / name).exists():
                raise FileNotFoundError(f'{model_dir / name} não existe; rode python humidity_model.py')
        import keras
        self.network = keras.models.load_model(model_dir / 'rede.keras')
        meta = joblib.load(model_dir / 'preprocessamento.joblib')
        self.features = meta['features']
        self.x_scaler = meta['x_scaler']
        self.y_mean = meta['y_mean']
        self.y_std = meta['y_std']
        self.info = {k: meta[k] for k in ('meses_de_treino', 'treinado_em')}

    def predict(self, matrix):
        z = self.network.predict(self.x_scaler.transform(np.asarray(matrix, float)), verbose=0).ravel()
        return z * self.y_std + self.y_mean


if __name__ == '__main__':
    train_and_save()
    print('model saved to', MODEL_DIR)
