"""Étape C : extrait les caractéristiques de chaque patch.

Lit patchs/patchs.csv et écrit patchs/caracteristiques.csv.
Préfixes des colonnes : tex_ (texture), cnt_ (contours), hist_ (histogrammes),
fft_ (fréquences), bruit_ (résidu de bruit et de compression).
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

DOSSIER = Path("patchs")


def stats(nom, a):
    return {f"{nom}_moy": a.mean(), f"{nom}_ecart": a.std(),
            f"{nom}_p95": np.percentile(a, 95), f"{nom}_max": a.max()}


def texture(gris):
    f = {}
    lbp = local_binary_pattern(gris, 8, 1, "uniform")
    for i, v in enumerate(np.histogram(lbp, bins=10, range=(0, 10))[0] / lbp.size):
        f[f"tex_lbp{i}"] = v
    glcm = graycomatrix(gris // 8, [1, 3], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
    for p in ("contrast", "homogeneity", "energy", "correlation"):
        v = graycoprops(glcm, p)
        f[f"tex_{p}_moy"], f[f"tex_{p}_ecart"] = v.mean(), v.std()
    return f


def contours(gris):
    gx, gy = cv2.Sobel(gris, cv2.CV_32F, 1, 0), cv2.Sobel(gris, cv2.CV_32F, 0, 1)
    force, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    f = {"cnt_densite": (cv2.Canny(gris, 80, 180) > 0).mean(), **stats("cnt_sobel", force)}
    h = np.histogram(angle % 180, bins=8, range=(0, 180), weights=force)[0]
    for i, v in enumerate(h / (h.sum() + 1e-9)):
        f[f"cnt_angle{i}"] = v
    return f


def histogrammes(img, gris):
    f = {f"hist_gris{i}": v for i, v in
         enumerate(np.histogram(gris, bins=32, range=(0, 256))[0] / gris.size)}
    for c, nom in enumerate("bvr"):
        for i, v in enumerate(np.histogram(img[..., c], bins=8, range=(0, 256))[0] / gris.size):
            f[f"hist_{nom}{i}"] = v
    return f


def frequences(gris):
    spectre = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gris.astype(float) - gris.mean()))))
    h, l = gris.shape
    y, x = np.ogrid[:h, :l]
    rayon = np.hypot(y - h / 2, x - l / 2) / (min(h, l) / 2)
    f = {}
    for i in range(8):                       # énergie par anneau, des basses aux hautes fréquences
        anneau = spectre[(rayon >= i / 8) & (rayon < (i + 1) / 8)]
        f[f"fft_anneau{i}_moy"], f[f"fft_anneau{i}_ecart"] = anneau.mean(), anneau.std()
    f["fft_hautes_sur_basses"] = spectre[rayon > .5].mean() / (spectre[rayon <= .5].mean() + 1e-9)
    return f


def bruit(img, gris):
    """Une zone retouchée n'a souvent pas le même grain que le reste."""
    residu = gris.astype(float) - cv2.medianBlur(gris, 3)
    blocs = residu[:128, :128].reshape(8, 16, 8, 16).std(axis=(1, 3))
    _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    ela = cv2.absdiff(img, cv2.imdecode(jpg, 1)).astype(float).mean(2)   # Error Level Analysis
    return {**stats("bruit_residu", np.abs(residu)), **stats("bruit_blocs", blocs),
            "bruit_blocs_min": blocs.min(), **stats("bruit_ela", ela)}


def extraire(chemin):
    img = cv2.imread(str(DOSSIER / chemin))
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return {"chemin": chemin, **texture(gris), **contours(gris), **histogrammes(img, gris),
            **frequences(gris), **bruit(img, gris)}


if __name__ == "__main__":
    patchs = pd.read_csv(DOSSIER / "patchs.csv")
    lignes = Parallel(n_jobs=-1)(delayed(extraire)(c) for c in patchs.chemin)
    df = patchs.merge(pd.DataFrame(lignes), on="chemin")
    df.to_csv(DOSSIER / "caracteristiques.csv", index=False)
    cols = [c for c in df.columns if c.split("_")[0] in ("tex", "cnt", "hist", "fft", "bruit")]
    print(f"{len(df)} patchs, {len(cols)} caractéristiques")
    print(pd.Series([c.split('_')[0] for c in cols]).value_counts().to_string())
    print("Valeurs manquantes :", int(df[cols].isna().sum().sum()))
