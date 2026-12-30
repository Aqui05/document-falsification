"""Étape B : découpe les documents en patchs étiquetés grâce aux masques.

  patchs/<split>/<0 ou 1>/*.png  +  patchs/patchs.csv
  train : patchs choisis et équilibrés ; autres splits : grille complète,
  pour pouvoir juger chaque document en entier.
"""
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from PIL import Image

REPO = "Toby05/documents-falsifies"
SORTIE = Path("patchs")
TAILLE, PAS, COTE_MAX = 128, 64, 1024
rng = random.Random(42)


def preparer(ligne):
    """Image RGB et masque booléen ; les grandes pages sont ramenées à COTE_MAX."""
    img = ligne["image"].convert("RGB")
    masque = ligne["mask"].convert("L") if ligne["mask"] else Image.new("L", img.size)
    f = min(1, COTE_MAX / max(img.size))
    if f < 1:
        taille = (round(img.width * f), round(img.height * f))
        img = img.resize(taille, Image.LANCZOS)
        masque = masque.resize(taille, Image.NEAREST)
    return np.array(img), np.array(masque) > 127


def positions(longueur):
    p = list(range(0, max(longueur - TAILLE, 0) + 1, PAS))
    if p[-1] + TAILLE < longueur:
        p.append(longueur - TAILLE)
    return p


def etiquette(masque, x, y):
    """1 = falsifié, 0 = intact, None = trop peu de retouche pour trancher."""
    n = masque[y:y + TAILLE, x:x + TAILLE].sum()
    if n == 0:
        return 0
    return 1 if n >= min(0.5 * masque.sum(), 0.05 * TAILLE ** 2) else None


def choisir_train(masque, n=6):
    """n positions qui contiennent la retouche, à des décalages variés."""
    ys, xs = np.nonzero(masque)
    H, L = masque.shape
    trouves = set()
    for _ in range(300):
        i = rng.randrange(len(xs))
        x = min(max(int(xs[i]) - rng.randrange(TAILLE), 0), L - TAILLE)
        y = min(max(int(ys[i]) - rng.randrange(TAILLE), 0), H - TAILLE)
        if etiquette(masque, x, y) == 1:
            trouves.add((x, y))
        if len(trouves) == n:
            break
    return sorted(trouves)


def hasard(img, n):
    """n positions non vides (on évite le papier blanc uni)."""
    H, L = img.shape[:2]
    out = []
    for _ in range(300):
        x, y = rng.randrange(L - TAILLE + 1), rng.randrange(H - TAILLE + 1)
        if img[y:y + TAILLE, x:x + TAILLE].std() > 12:
            out.append((x, y))
        if len(out) == n:
            break
    return out


def main():
    ds = load_dataset(REPO)
    if SORTIE.exists():
        shutil.rmtree(SORTIE)
    lignes = []

    def sauver(img, x, y, split, label, r):
        nom = f"{split}/{label}/{r['source_id']}_{r['label']}_{x}_{y}.png"
        chemin = SORTIE / nom
        if chemin.exists():
            return
        chemin.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img[y:y + TAILLE, x:x + TAILLE]).save(chemin)
        lignes.append(dict(chemin=nom, split=split, label=label, source_id=r["source_id"],
                           doc_label=r["label"], x=x, y=y))

    for split, donnees in ds.items():
        paires = {}
        for r in donnees:
            paires.setdefault(r["source_id"], {})[r["label"]] = r
        for paire in paires.values():
            (orig, _), (faux, masque) = preparer(paire[0]), preparer(paire[1])
            if split == "train":
                pos = choisir_train(masque)
                for x, y in pos:                       # même zone : falsifiée / intacte
                    sauver(faux, x, y, split, 1, paire[1])
                    sauver(orig, x, y, split, 0, paire[0])
                for x, y in hasard(orig, len(pos)):    # autres zones intactes
                    sauver(orig, x, y, split, 0, paire[0])
            else:
                H, L = masque.shape
                for y in positions(H):
                    for x in positions(L):
                        for img, m, r in ((orig, np.zeros_like(masque), paire[0]),
                                          (faux, masque, paire[1])):
                            e = etiquette(m, x, y)
                            # -1 = ambigu : ignoré patch par patch, mais compté
                            # dans le score du document
                            sauver(img, x, y, split, -1 if e is None else e, r)

    df = pd.DataFrame(lignes)
    df.to_csv(SORTIE / "patchs.csv", index=False)
    print(df.groupby(["split", "label"]).size().unstack())

    # planche de contrôle : en haut les patchs intacts, en bas les mêmes falsifiés
    tr = df[(df.split == "train")]
    faux = tr[tr.label == 1].sample(8, random_state=1)
    planche = Image.new("RGB", (8 * (TAILLE + 6), 2 * (TAILLE + 6)), (200, 0, 0))
    for i, r in enumerate(faux.itertuples()):
        intact = tr[(tr.source_id == r.source_id) & (tr.label == 0) & (tr.x == r.x) & (tr.y == r.y)]
        for ligne, chemin in enumerate((intact.chemin.iloc[0], r.chemin)):
            planche.paste(Image.open(SORTIE / chemin), (i * (TAILLE + 6), ligne * (TAILLE + 6)))
    planche.save("apercu_patchs.png")


if __name__ == "__main__":
    main()
