import numpy as np
from sklearn.datasets import fetch_openml

# 70 000 chiffres de 28 × 28 pixels (téléchargés une fois)
X, y = fetch_openml("mnist_784", return_X_y=True,
                    as_frame=False)
X = X / 255.0                      # pixels entre 0 et 1
y = y.astype(int)
X_app, y_app = X[:50000], y[:50000]            # exercices
X_val, y_val = X[50000:60000], y[50000:60000]  # examen blanc
T = np.eye(10)[y_app]              # bonne réponse : 10 cases

def sig(z):
    return 1 / (1 + np.exp(-z))

rng = np.random.default_rng(0)
W1 = rng.normal(0, 784 ** -0.5, (784, 128)); b1 = np.zeros(128)
W2 = rng.normal(0, 128 ** -0.5, (128, 10));  b2 = np.zeros(10)
pas, lot = 1.0, 10
c = pas / lot

for passage in range(1, 21):
    ordre = rng.permutation(50000)
    for k in range(0, 50000, lot):
        i = ordre[k:k + lot]
        x, t = X_app[i], T[i]
        h = sig(x @ W1 + b1)               # passe avant
        s = sig(h @ W2 + b2)
        d_s = 2 * (s - t) * s * (1 - s)    # passe arrière
        d_h = (d_s @ W2.T) * h * (1 - h)
        W2 -= c * h.T @ d_s;  b2 -= c * d_s.sum(0)
        W1 -= c * x.T @ d_h;  b1 -= c * d_h.sum(0)
    rep = sig(sig(X_val @ W1 + b1) @ W2 + b2).argmax(1)
    print(passage, "examen blanc :", (rep == y_val).mean())
