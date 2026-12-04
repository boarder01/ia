"""Même calcul (couche cachée du réseau des chiffres pour 100 images), fait de trois façons."""
import time
import numpy as np

d = np.load("mnist.npz")
X = d["sx"][:100].astype(np.float64)                    # 100 images de 784 pixels
W = np.load("mnist_poids.npz")["W1"].astype(np.float64)  # 784 x 128 poids
Xl, Wl = X.tolist(), W.tolist()

# 1. Une multiplication après l'autre, en Python pur
t0 = time.perf_counter()
S1 = [[0.0]*128 for _ in range(100)]
for i in range(100):                 # chaque image
    for j in range(128):             # chaque neurone caché
        s = 0.0
        for k in range(784):         # chaque pixel
            s += Xl[i][k]*Wl[k][j]
        S1[i][j] = s
t1 = time.perf_counter() - t0

# 2. Image par image, mais chaque image en un seul bloc (numpy)
t0 = time.perf_counter()
S2 = np.array([X[i] @ W for i in range(100)])
t2 = time.perf_counter() - t0

# 3. Les 100 images d'un coup : une seule multiplication de tableaux
t0 = time.perf_counter()
for _ in range(100):
    S3 = X @ W
t3 = (time.perf_counter() - t0)/100

assert np.allclose(S1, S3) and np.allclose(S2, S3)
print("multiplications :", 100*128*784)
print("python pur  : %.3f s" % t1)
print("par image   : %.5f s" % t2)
print("en bloc     : %.6f s" % t3)
print("rapport     : %.0f" % (t1/t3))
