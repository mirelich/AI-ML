import os
from pathlib import Path
os.environ.setdefault("KERAS_BACKEND", "jax")
import keras
import numpy as np

ROOT = Path(__file__).resolve().parent
LABELS = ['Футболка', 'Брюки', 'Пуловер', 'Платье', 'Пальто',
          'Сандалии', 'Рубашка', 'Кроссовки', 'Сумка', 'Ботильоны']


def normalize(x):
    return np.asarray(x, dtype='float32').reshape(-1, 28, 28, 1) / 255
