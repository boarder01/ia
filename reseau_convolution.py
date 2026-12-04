"""Petit réseau à convolution pour les chiffres manuscrits (chapitre 14), en numpy pur.

Loupe 1 : 8 filtres de 5 x 5  -> ReLU -> résumé 2 x 2 (on garde le maximum)
Loupe 2 : 16 filtres de 5 x 5 x 8 -> ReLU -> résumé 2 x 2
Puis 10 neurones de sortie (sigmoïde) reliés aux 4 x 4 x 16 = 256 valeurs restantes.
Erreur au carré et mini-lots, comme au chapitre 10. Environ 6 000 poids au total.

Lancer : python3 reseau_convolution.py  (il faut le fichier mnist.npz, voir preparer_mnist.py)
"""
import numpy as np, json, time
from numpy.lib.stride_tricks import sliding_window_view as fenetres


def sig(z):
    return 1/(1 + np.exp(-z))


def initialiser(rng):
    return {"K1": rng.normal(0, np.sqrt(2/25), (25, 8)).astype(np.float32), "c1": np.zeros(8, np.float32),
            "K2": rng.normal(0, np.sqrt(2/200), (200, 16)).astype(np.float32), "c2": np.zeros(16, np.float32),
            "W3": rng.normal(0, np.sqrt(1/256), (256, 10)).astype(np.float32), "b3": np.zeros(10, np.float32)}


def nb_poids(P):
    return sum(v.size for v in P.values())


def resume2(A):
    """Résumé 2 x 2 : on garde le maximum de chaque carré de 2 x 2 cases."""
    n, h, w, c = A.shape
    B = A.reshape(n, h//2, 2, w//2, 2, c).transpose(0, 1, 3, 5, 2, 4).reshape(n, h//2, w//2, c, 4)
    k = B.argmax(-1)                                     # la case gagnante de chaque carré
    M = np.take_along_axis(B, k[..., None], -1)[..., 0]
    masque = (np.arange(4) == k[..., None]).reshape(n, h//2, w//2, c, 2, 2).transpose(0, 1, 4, 2, 5, 3)
    return M, masque


def avant(P, X, garder=False):
    n = len(X)
    X = X.reshape(n, 28, 28)
    F1 = fenetres(X, (5, 5), axis=(1, 2)).reshape(n*24*24, 25)           # toutes les positions de la loupe 1
    Z1 = (F1 @ P["K1"] + P["c1"]).reshape(n, 24, 24, 8)
    A1 = np.maximum(Z1, 0)
    R1, m1 = resume2(A1)                                                  # 12 x 12 x 8
    F2 = fenetres(R1, (5, 5), axis=(1, 2)).reshape(n*8*8, 8*25)          # toutes les positions de la loupe 2
    Z2 = (F2 @ P["K2"] + P["c2"]).reshape(n, 8, 8, 16)
    A2 = np.maximum(Z2, 0)
    R2, m2 = resume2(A2)                                                  # 4 x 4 x 16
    H = R2.reshape(n, 256)
    Y = sig(H @ P["W3"] + P["b3"])
    if garder:
        return Y, (F1, Z1, m1, F2, Z2, m2, H)
    return Y


def lot(P, X, T, pas):
    n = len(X)
    Y, (F1, Z1, m1, F2, Z2, m2, H) = avant(P, X, garder=True)
    d_y = 2*(Y - T)*Y*(1 - Y)                                             # δ des 10 sorties
    g = {"W3": H.T @ d_y, "b3": d_y.sum(0)}
    d_R2 = (d_y @ P["W3"].T).reshape(n, 4, 1, 4, 1, 16)
    d_Z2 = (m2*d_R2).reshape(n, 8, 8, 16)*(Z2 > 0)                        # on remonte le résumé puis la ReLU
    d_Z2 = d_Z2.reshape(n*64, 16)
    g["K2"] = F2.T @ d_Z2; g["c2"] = d_Z2.sum(0)
    d_F2 = (d_Z2 @ P["K2"].T).reshape(n, 8, 8, 8, 5, 5)
    d_R1 = np.zeros((n, 12, 12, 8), np.float32)
    for i in range(5):                                                    # chaque case de la loupe renvoie sa part
        for j in range(5):
            d_R1[:, i:i+8, j:j+8, :] += d_F2[:, :, :, :, i, j]
    d_Z1 = (m1*d_R1.reshape(n, 12, 1, 12, 1, 8)).reshape(n, 24, 24, 8)*(Z1 > 0)
    d_Z1 = d_Z1.reshape(n*576, 8)
    g["K1"] = F1.T @ d_Z1; g["c1"] = d_Z1.sum(0)
    for k in P:
        P[k] -= pas/n*g[k]


def precision(P, X, y, taille=1000):
    bons = 0
    for k in range(0, len(X), taille):
        bons += (avant(P, X[k:k+taille]).argmax(1) == y[k:k+taille]).sum()
    return bons/len(X)


if __name__ == "__main__":
    d = np.load("mnist.npz")
    tx, ty, vx, vy, sx, sy = (d[k] for k in ("tx", "ty", "vx", "vy", "sx", "sy"))
    T = np.zeros((len(ty), 10), np.float32); T[np.arange(len(ty)), ty] = 1
    rng = np.random.default_rng(2026)
    P = initialiser(rng)
    print("poids :", nb_poids(P))
    hist = []
    t0 = time.time()
    for e in range(1, 11):
        ordre = rng.permutation(len(tx))
        for k in range(0, len(tx), 10):
            i = ordre[k:k+10]
            lot(P, tx[i], T[i], pas=0.1)
        hist.append(float(precision(P, vx, vy)))
        print(e, "examen blanc %.4f" % hist[-1], "%.0f s" % (time.time() - t0), flush=True)
    test = float(precision(P, sx, sy))
    print("examen final", test)
    np.savez_compressed("convolution_poids.npz", **P)
    json.dump({"poids": nb_poids(P), "hist": hist, "test": test, "secondes": time.time() - t0},
              open("convolution_resultats.json", "w"), indent=1)
