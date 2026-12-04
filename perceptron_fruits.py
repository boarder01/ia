import numpy as np

# 60 fruits : largeur et hauteur en cm, espèce -1 / +1
donnees = np.loadtxt("fruits.csv", delimiter=";",
                     skiprows=1)
fruits = donnees[:, 1:3]
especes = donnees[:, 3]    # -1 = pomme, +1 = poire

# Mesurer chaque fruit depuis le « fruit moyen »
moyen = fruits.mean(axis=0)
ecarts = fruits - moyen

poids = np.zeros(2)        # largeur, hauteur
biais = 0.0
pas = 0.1                  # taux d'apprentissage

for passage in range(1, 101):
    corrections = 0
    for e, espece in zip(ecarts, especes):
        score = poids @ e + biais          # additionner
        reponse = 1 if score > 0 else -1   # trancher
        if reponse != espece:              # se corriger
            poids += pas * espece * e
            biais += pas * espece
            corrections += 1
    print("passage", passage, ":", corrections)
    if corrections == 0:
        break

print("poids :", poids.round(3), "biais :", biais)
