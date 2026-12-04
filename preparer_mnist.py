"""Crée mnist.npz (même découpage que dans le livre) : 50 000 exercices, 10 000 examen blanc, 10 000 examen final."""
import numpy as np
from sklearn.datasets import fetch_openml
X, y = fetch_openml("mnist_784", return_X_y=True, as_frame=False)
X = (X / 255.0).astype(np.float32); y = y.astype(np.int64)
np.savez_compressed("mnist.npz", tx=X[:50000], ty=y[:50000], vx=X[50000:60000], vy=y[50000:60000],
                    sx=X[60000:], sy=y[60000:])
