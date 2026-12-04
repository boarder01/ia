"""Expérience du chapitre 14 : on décale les chiffres de l'examen final de quelques pixels.
Le réseau « tout connecté » du chapitre 10 et le petit réseau à convolution sont-ils encore capables de les lire ?
Il faut mnist.npz, mnist_poids.npz (mnist_reseau.py) et convolution_poids.npz (reseau_convolution.py)."""
import numpy as np, json
import reseau_convolution as rc


def decaler(X, dx, dy):
    """Décale des images 28 x 28 de dx pixels vers la droite et dy vers le bas (les bords sont remplis de blanc)."""
    I = X.reshape(-1, 28, 28)
    J = np.zeros_like(I)
    ys, yd = (slice(0, 28 - dy), slice(dy, 28)) if dy >= 0 else (slice(-dy, 28), slice(0, 28 + dy))
    xs, xd = (slice(0, 28 - dx), slice(dx, 28)) if dx >= 0 else (slice(-dx, 28), slice(0, 28 + dx))
    J[:, yd, xd] = I[:, ys, xs]
    return J.reshape(len(X), 784)


def tout_connecte(D, X):
    s = lambda z: 1/(1 + np.exp(-z))
    return s(s(X @ D["W1"] + D["b1"]) @ D["W2"] + D["b2"])


if __name__ == "__main__":
    d = np.load("mnist.npz"); sx, sy = d["sx"], d["sy"]
    D = dict(np.load("mnist_poids.npz")); C = dict(np.load("convolution_poids.npz"))
    res = {"decalage": [], "tout_connecte": [], "convolution": []}
    for s in range(0, 7):
        a, b = [], []
        for dx, dy in [(s, 0), (-s, 0), (0, s), (0, -s)]:
            X = decaler(sx, dx, dy)
            a.append((tout_connecte(D, X).argmax(1) == sy).mean())
            b.append(rc.precision(C, X, sy))
        res["decalage"].append(s); res["tout_connecte"].append(float(np.mean(a))); res["convolution"].append(float(np.mean(b)))
        print(s, "pixels : tout connecté %.3f   convolution %.3f" % (np.mean(a), np.mean(b)))
    json.dump(res, open("decalage_resultats.json", "w"), indent=1)
