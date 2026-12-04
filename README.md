# Comment une machine apprend — les programmes du livre

Ce dépôt rassemble les programmes Python du livre *Comment une machine apprend. L'intelligence artificielle expliquée en schémas, du neurone aux IA d'aujourd'hui*.

Ils permettent de refaire toutes les expériences du livre sur un ordinateur ordinaire, sans carte graphique : le perceptron des pommes et des poires, la rétropropagation du va-et-vient, le réseau qui lit les chiffres manuscrits, la loupe qui glisse et le modèle qui devine le mot suivant.

## Installation

1. Installez Python 3 depuis [python.org](https://www.python.org/downloads/).
2. Téléchargez ce dépôt : bouton vert **Code**, puis **Download ZIP**. Décompressez-le.
3. Ouvrez un terminal dans le dossier décompressé et installez les bibliothèques :

```
pip install -r requirements.txt
```

4. Lancez un programme, par exemple :

```
python3 perceptron_fruits.py
```

Sous Windows, la commande s'appelle souvent `python` ou `py` au lieu de `python3`.

## Les programmes

| Chapitre | Programme | Ce qu'il fait |
|---|---|---|
| 3 | `perceptron_fruits.py` | Le perceptron qui apprend à séparer les pommes des poires (`fruits.csv`). |
| 9 | `retropropagation_xor.py` | Le réseau de trois neurones du va-et-vient, entraîné par rétropropagation. |
| 10 | `reseau_chiffres.py` | Le programme imprimé dans le livre : il télécharge les 70 000 chiffres manuscrits MNIST et entraîne le réseau 784-128-10. |
| 10 | `preparer_mnist.py` | Télécharge MNIST et crée `mnist.npz` : 50 000 exercices, 10 000 examens blancs, 10 000 examens finals. |
| 10 | `mnist_reseau.py` | Les expériences du chapitre 10 : le réseau complet, le surapprentissage et l'effet de la taille du jeu de données. Il enregistre les poids appris dans `mnist_poids.npz`. |
| 12 | `experience_boucles.py` | Le même calcul fait de trois façons : en Python pur, image par image et en un seul bloc. |
| 14 | `reseau_convolution.py` | Le petit réseau à convolution (5 994 poids), écrit avec numpy seulement. |
| 14 | `decalage.py` | L'expérience des chiffres décalés : réseau tout connecté contre réseau à convolution. |
| 15 | `mot_suivant.py` | Le plus simple des modèles de langage : deviner le mot suivant en comptant. |

## Dans quel ordre ?

Les programmes des chapitres 3, 9 et 15, ainsi que `reseau_chiffres.py`, fonctionnent seuls. Ceux des chapitres 12 et 14 réutilisent des fichiers créés par d'autres programmes. Lancez-les dans cet ordre :

```
python3 preparer_mnist.py        # crée mnist.npz (téléchargement de MNIST)
python3 mnist_reseau.py          # chapitre 10 ; crée mnist_poids.npz (plusieurs minutes)
python3 experience_boucles.py    # chapitre 12
python3 reseau_convolution.py    # chapitre 14 ; crée convolution_poids.npz (environ deux minutes)
python3 decalage.py              # chapitre 14
```

Les résultats peuvent différer légèrement de ceux du livre : les chiffres MNIST sont ici téléchargés depuis OpenML, et les temps de calcul dépendent de l'ordinateur.

## Deviner le mot suivant

`mot_suivant.py` lit n'importe quel texte en français, enregistré au format texte (UTF-8) :

```
python3 mot_suivant.py mon_texte.txt
```

Essayez-le sur un roman du domaine public, sur vos notes de cours ou sur vos messages : chaque texte donne au modèle un « style » différent. Dans le livre, le programme a lu le texte des chapitres 1 à 14.

## À vous de jouer

- Dans `perceptron_fruits.py`, changez le taux d'apprentissage (`pas`) et observez le nombre de corrections.
- Ajoutez vos propres fruits dans `fruits.csv` : largeur et hauteur en centimètres, `-1` pour une pomme et `1` pour une poire.
- Dans `reseau_chiffres.py`, essayez 32 ou 512 neurones cachés au lieu de 128.
- Dans `reseau_convolution.py`, changez le nombre de loupes ou leur taille.

## Licence

Le code est publié sous licence MIT : vous pouvez l'utiliser, le modifier et le partager librement, par exemple en classe.
