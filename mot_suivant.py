"""Le plus simple des modèles de langage (chapitre 15) : deviner le mot suivant en comptant.

Le programme lit un texte, compte quel mot suit quel mot, puis écrit de nouvelles phrases
en tirant chaque mot au hasard selon ces comptes.

Lancer : python3 mot_suivant.py mon_texte.txt
(n'importe quel texte en français, enregistré en UTF-8 : un roman du domaine public, vos notes de cours…)
Dans le livre, le programme a lu le texte des chapitres 1 à 14 ; ce texte n'est pas fourni ici.
"""
import re, random, collections


def lire_texte(fichier, fin="@chapitre 15"):
    """Lit le texte (pour le texte du livre : de l'introduction jusqu'au chapitre 14, sans les balises de mise en page)."""
    lignes, dans_code = [], False
    for l in open(fichier, encoding="utf-8"):
        l = l.strip()
        if l.startswith(fin):
            break
        if l.startswith(":::code"):
            dans_code = True
        if dans_code:
            if l == ":::":
                dans_code = False
            continue
        if not l or l[0] in "@!:$?#" or l.startswith("|"):
            continue
        l = l.lstrip("- ")
        l = re.sub(r"\[\[\w+:([^\]]+)\]\]", r"\1", l).replace("**", "").replace("*", "")
        lignes.append(l)
    return " ".join(lignes)


def decouper(texte):
    """Découpe en mots : « l'erreur » donne « l' » puis « erreur » ; la ponctuation forte compte comme un mot."""
    texte = texte.lower().replace("’", "'")
    return re.findall(r"[a-zàâäçéèêëîïôöùûüœ0-9]+'?|[.?!]", texte)


def compter(mots):
    suivants = collections.defaultdict(collections.Counter)
    for a, b in zip(mots, mots[1:]):
        suivants[a][b] += 1
    return suivants


def ecrire(suivants, debut, hasard, maxi=40):
    phrase = [debut]
    while phrase[-1] not in ".?!" and len(phrase) < maxi:
        c = suivants[phrase[-1]]
        phrase.append(hasard.choices(list(c), weights=list(c.values()))[0])
    return phrase


def joli(phrase):
    t = " ".join(phrase)
    t = re.sub(r"' ", "'", t).replace(" .", ".").replace(" ?", " ?")
    return t[0].upper() + t[1:]


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        sys.exit("Indiquez un fichier texte, par exemple : python3 mot_suivant.py mon_texte.txt")
    mots = decouper(lire_texte(sys.argv[1]))
    suivants = compter(mots)
    vocabulaire = sorted(set(mots))
    paires = sum(len(c) for c in suivants.values())
    print(len(mots), "mots lus,", len(vocabulaire), "mots différents")
    print(paires, "paires différentes observées sur", len(vocabulaire)**2, "possibles")
    resultats = {"mots": len(mots), "vocabulaire": len(vocabulaire), "paires": paires, "suivants": {}}
    frequents = [m for m, n in collections.Counter(mots).most_common(40) if m not in ".?!"]
    etudies = [x for x in ["réseau", "neurone", "poids", "erreur", "la"] if x in suivants][:3]
    etudies += [x for x in frequents if x not in etudies][:3]
    for m in etudies:
        c = suivants[m]; total = sum(c.values())
        top = [(b, n, round(n/total, 3)) for b, n in c.most_common(6)]
        resultats["suivants"][m] = {"total": total, "top": top}
        print(m, total, top)
    hasard = random.Random(15)
    resultats["phrases"] = []
    for k in range(12):
        p = joli(ecrire(suivants, "le" if "le" in suivants else frequents[0], hasard))
        resultats["phrases"].append(p)
        print("-", p)
