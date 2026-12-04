"""Réseau 784 -> 128 -> 10 entraîné sur MNIST (chapitre 10).
Mêmes ingrédients qu'au chapitre 9 : sigmoïdes, erreur au carré, rétropropagation, mais par mini-lots."""
import numpy as np, json, time

def sig(z):
    return 1/(1 + np.exp(-z))

def charger():
    d = np.load("mnist.npz")
    return d["tx"], d["ty"], d["vx"], d["vy"], d["sx"], d["sy"]

def un_parmi_dix(y):
    t = np.zeros((len(y), 10), np.float32); t[np.arange(len(y)), y] = 1; return t

def initialiser(rng, cache=128):
    return [rng.normal(0, 1/np.sqrt(784), (784, cache)).astype(np.float32), np.zeros(cache, np.float32),
            rng.normal(0, 1/np.sqrt(cache), (cache, 10)).astype(np.float32), np.zeros(10, np.float32)]

def avant(P, X):
    W1, b1, W2, b2 = P
    H = sig(X @ W1 + b1); Y = sig(H @ W2 + b2)
    return H, Y

def evaluer(P, X, y):
    _, Y = avant(P, X)
    cout = ((Y - un_parmi_dix(y))**2).sum(1).mean()
    return float((Y.argmax(1) == y).mean()), float(cout)

def epoque(P, X, T, rng, lot=10, pas=1.0):
    W1, b1, W2, b2 = P
    ordre = rng.permutation(len(X))
    for k in range(0, len(X), lot):
        i = ordre[k:k + lot]; x, t = X[i], T[i]
        h = sig(x @ W1 + b1); y = sig(h @ W2 + b2)
        d_y = 2*(y - t)*y*(1 - y)                     # δ des 10 sorties
        d_h = (d_y @ W2.T)*h*(1 - h)                  # δ des 128 neurones cachés
        n = len(i)
        W2 -= pas/n*(h.T @ d_y); b2 -= pas/n*d_y.sum(0)
        W1 -= pas/n*(x.T @ d_h); b1 -= pas/n*d_h.sum(0)
    return P

if __name__ == "__main__":
    tx, ty, vx, vy, sx, sy = charger()
    rng = np.random.default_rng(2026)
    res = {}
    # 1) Entraînement complet : 50 000 exemples, 20 passages
    P = initialiser(rng); T = un_parmi_dix(ty)
    hist = {"train": [evaluer(P, tx, ty)], "val": [evaluer(P, vx, vy)]}
    t0 = time.time()
    for e in range(1, 21):
        P = epoque(P, tx, T, rng)
        hist["train"].append(evaluer(P, tx, ty)); hist["val"].append(evaluer(P, vx, vy))
        print(e, "train %.4f val %.4f" % (hist["train"][-1][0], hist["val"][-1][0]), "%.0fs" % (time.time() - t0), flush=True)
    test = evaluer(P, sx, sy)
    print("test", test)
    np.savez_compressed("mnist_poids.npz", W1=P[0], b1=P[1], W2=P[2], b2=P[3])
    res["complet"] = {"hist": hist, "test": test}
    # 2) Surapprentissage : 1 000 exemples, 300 passages
    rng2 = np.random.default_rng(7)
    P2 = initialiser(rng2); Xp, yp = tx[:1000], ty[:1000]; Tp = un_parmi_dix(yp)
    h2 = {"train": [evaluer(P2, Xp, yp)], "val": [evaluer(P2, vx, vy)]}
    for e in range(1, 301):
        P2 = epoque(P2, Xp, Tp, rng2, lot=10, pas=0.5)
        if e % 5 == 0 or e < 5:
            h2["train"].append(evaluer(P2, Xp, yp)); h2["val"].append(evaluer(P2, vx, vy))
            h2.setdefault("ep", [0]).append(e)
    print("surapp. final train", h2["train"][-1], "val", h2["val"][-1], "meilleure val", max(v[0] for v in h2["val"]))
    res["surapp"] = h2
    json.dump(res, open("mnist_resultats.json", "w"))
