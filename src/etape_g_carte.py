"""Étape G : visualise les zones suspectes avec le CNN entraîné.

  python etape_g_carte.py                     # exemples pris dans test et test_manual
  python etape_g_carte.py --image mon_doc.jpg # un document au choix
Résultats dans cartes/ : à gauche le document (vraie retouche en vert si connue),
à droite la carte de suspicion (rouge = suspect).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from datasets import load_dataset
from PIL import Image
from tensorflow import keras

import etape_e_dl  # noqa: F401  (déclare la couche PasseHaut)
from etape_b_patchs import PAS, REPO, TAILLE, positions, preparer

SORTIE = Path("cartes")
modele = keras.models.load_model("modeles_dl/CNN.keras")
seuils = json.loads(Path("modeles_dl/CNN_seuils.json").read_text())


def predire(img, pos):
    lot = np.stack([img[y:y + TAILLE, x:x + TAILLE] for x, y in pos]).astype("float32")
    return modele.predict(lot, batch_size=64, verbose=0).ravel()


def analyser(img):
    """Retourne (score du document, carte de suspicion entre 0 et 1)."""
    H, L = img.shape[:2]
    # score : même grille et même règle que pendant l'évaluation
    p = predire(img, [(x, y) for y in positions(H) for x in positions(L)])
    score = float(np.sort(p)[-3:].mean())
    # carte : grille deux fois plus serrée, moyenne des patchs qui couvrent chaque pixel
    serre = lambda n: sorted(set(positions(n)) | set(range(0, n - TAILLE + 1, PAS // 2)))
    pos = [(x, y) for y in serre(H) for x in serre(L)]
    somme, compte = np.zeros((H, L)), np.zeros((H, L))
    for (x, y), v in zip(pos, predire(img, pos)):
        somme[y:y + TAILLE, x:x + TAILLE] += v
        compte[y:y + TAILLE, x:x + TAILLE] += 1
    return score, somme / compte


def dessiner(nom, img, masque=None):
    # complète les images plus petites qu'un patch
    bas, droite = max(TAILLE - img.shape[0], 0), max(TAILLE - img.shape[1], 0)
    img = np.pad(img, ((0, bas), (0, droite), (0, 0)), constant_values=255)
    score, carte = analyser(img)
    verdict = "SUSPECT" if score >= seuils["doc"] else "rien detecte"
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    gauche = bgr.copy()
    if masque is not None and masque.any():
        c, _ = cv2.findContours(cv2.dilate(masque.astype(np.uint8), np.ones((11, 11))), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(gauche, c, -1, (0, 170, 0), 2)
    chaleur = cv2.applyColorMap((carte * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (carte * 0.75)[..., None]
    droite_img = (bgr * (1 - alpha) + chaleur * alpha).astype(np.uint8)
    bandeau = np.zeros((34, bgr.shape[1] * 2 + 10, 3), np.uint8)
    cv2.putText(bandeau, f"{nom} | score {score:.2f} | {verdict}", (8, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    separation = np.zeros((bgr.shape[0], 10, 3), np.uint8)
    SORTIE.mkdir(exist_ok=True)
    cv2.imwrite(str(SORTIE / f"{nom}.png"),
                np.vstack([bandeau, np.hstack([gauche, separation, droite_img])]))
    print(f"{nom:32s} score {score:.2f}  {verdict}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    if args.image:
        img, _ = preparer({"image": Image.open(args.image), "mask": None})
        dessiner(args.image.stem, img)
        return
    ds = load_dataset(REPO)
    for split, nb_faux, nb_orig in (("test", 6, 2), ("test_manual", 4, 1)):
        restants = {1: nb_faux, 0: nb_orig}
        # ordre du dataset : aucun tri selon la réussite du modèle
        for r in ds[split]:
            if restants[r["label"]] > 0:
                restants[r["label"]] -= 1
                img, masque = preparer(r)
                etat = "falsifie" if r["label"] else "original"
                dessiner(f"{split}_{r['source_id']}_{etat}", img, masque)


if __name__ == "__main__":
    main()
