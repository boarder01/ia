import numpy as np

def sigmoide(z):
    return 1 / (1 + np.exp(-z))

# Les 4 cas du va-et-vient : (A, B) -> lampe
entrees = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
lampe = np.array([0, 1, 1, 0])

# Réglages de départ (chapitre 9)
W1 = np.array([[0.5, 0.4], [-0.3, 0.6]])  # vers h1, h2
b1 = np.array([-0.2, 0.1])
W2 = np.array([0.7, -0.4])                # h1, h2 -> y
b2 = 0.1
pas = 1.0                                 # taux d'apprentissage

for passage in range(1, 1001):
    for x, t in zip(entrees, lampe):
        # 1. passe avant
        h = sigmoide(W1 @ x + b1)
        y = sigmoide(W2 @ h + b2)
        # 2. passe arrière : les « δ »
        d_y = 2 * (y - t) * y * (1 - y)
        d_h = d_y * W2 * h * (1 - h)
        # 3. corrections (descente de gradient)
        W2 -= pas * d_y * h
        b2 -= pas * d_y
        W1 -= pas * np.outer(d_h, x)
        b1 -= pas * d_h
    if passage in (200, 420, 1000):
        H = sigmoide(entrees @ W1.T + b1)
        Y = sigmoide(H @ W2 + b2)
        print(passage, Y.round(3), ((Y - lampe) ** 2).sum().round(4))
