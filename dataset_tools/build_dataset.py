"""Construit le dataset combiné : originaux du dépôt git + paires locales.

Usage :
  python build_dataset.py --git-data repo/data --local base_14_paires --out dataset
  python build_dataset.py ... --apercu 8     # planche d'échantillons seulement
Dépendances : opencv-python-headless, numpy, pandas, pytesseract (+ tesseract-ocr)
"""
import argparse, random, shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytesseract

SEED = 42
EXCLUS = {"programme_01", "facture_03", "facture_04"}  # non fictifs / origine douteuse
TYPES = ["texte", "remplacement", "ajout", "suppression"]


# ---------------------------------------------------------------- détection
def mots(img):
    """Boîtes (x, y, w, h, texte) des mots lus par OCR."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    d = pytesseract.image_to_data(g, config="--psm 11", output_type=pytesseract.Output.DICT)
    out = []
    for i, t in enumerate(d["text"]):
        x, y, w, h = (d[k][i] // 3 for k in ("left", "top", "width", "height"))
        if float(d["conf"][i]) > 50 and len(t.strip()) >= 2 and 6 <= h <= 40 and w >= 8:
            out.append((x, y, w, h, t.strip()))
    return out


def glyphes(img, box):
    """Boîtes des caractères d'un mot (composantes connexes)."""
    x, y, w, h = box[:4]
    g = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if b.mean() > 127:          # le texte doit être la partie blanche
        b = 255 - b
    n, _, s, _ = cv2.connectedComponentsWithStats(b)
    return [(x + a, y + c, l, t) for a, c, l, t, aire in s[1:n]
            if t >= 0.6 * h and 2 <= l <= h and aire >= 6]


# ------------------------------------------------------------- falsifications
def coller(img, patch, x, y):
    img[y:y + patch.shape[0], x:x + patch.shape[1]] = patch


def f_texte(img, W, rng, _):
    """Remplace un chiffre par un autre glyphe du même document."""
    chiffres = [g for m in W if sum(c.isdigit() for c in m[4]) >= max(2, .75 * len(m[4])) for g in glyphes(img, m)]
    rng.shuffle(chiffres)
    src_img = img.copy()
    for cx, cy, cw, ch in chiffres:
        cible = src_img[cy:cy + ch, cx:cx + cw].astype(float)
        cands = [g for g in chiffres if abs(g[3] - ch) <= 1 and abs(g[2] - cw) <= 1]
        rng.shuffle(cands)
        for sx, sy, sw, sh in cands:
            p = cv2.resize(src_img[sy:sy + sh, sx:sx + sw], (cw, ch))
            fond = np.abs(np.median(p, (0, 1)) - np.median(cible, (0, 1))).mean()
            if np.abs(p - cible).mean() > 25 and fond < 20:   # forme différente, même fond
                coller(img, p, cx, cy)
                return (cx, cy, cw, ch)


def f_remplacement(img, W, rng, donneur):
    """Colle un mot venant d'un autre document (splicing)."""
    d_img, d_W = donneur
    # les nombres d'abord, remplacés par des nombres : plus crédible
    nombre = lambda t: sum(c.isdigit() for c in t) > len(t) / 2
    cibles = sorted(rng.sample(W, len(W)), key=lambda m: not nombre(m[4]))
    for x, y, w, h, t in cibles:
        c = [m for m in d_W if abs(m[3] - h) <= 2 and 0.8 <= m[2] / w <= 1.25 and m[4] != t and nombre(m[4]) == nombre(t)]
        if c:
            sx, sy, sw, sh, _ = rng.choice(c)
            p = cv2.resize(d_img[sy:sy + sh, sx:sx + sw], (w, h)).astype(float)
            p += np.median(img[y:y + h, x:x + w], (0, 1)) - np.median(p, (0, 1))  # ajuste le fond
            coller(img, np.clip(p, 0, 255).astype(np.uint8), x, y)
            return (x, y, w, h)


def f_suppression(img, W, rng, _):
    """Efface un mot puis reconstitue le fond (inpainting + grain)."""
    if not W:
        return None
    x, y, w, h, _t = rng.choice(W)
    m = np.zeros(img.shape[:2], np.uint8)
    m[max(y - 1, 0):y + h + 1, max(x - 1, 0):x + w + 1] = 255
    rec = cv2.inpaint(img, m, 3, cv2.INPAINT_TELEA).astype(float)
    grain = np.random.default_rng(rng.randrange(10**9)).normal(0, 1.8, rec.shape)
    img[m > 0] = np.clip(rec + grain, 0, 255).astype(np.uint8)[m > 0]
    return (max(x - 1, 0), max(y - 1, 0), w + 2, h + 2)


def f_ajout(img, W, rng, _):
    """Ajoute un tampon semi-transparent sur une zone peu chargée."""
    H, L = img.shape[:2]
    r = rng.randint(int(min(H, L) * .055), int(min(H, L) * .085))
    bords = cv2.Canny(img, 80, 180)
    pos = [(rng.randint(r + 20, L - r - 20), rng.randint(r + 20, H - r - 20)) for _ in range(40)]
    cx, cy = min(pos, key=lambda p: bords[p[1] - r:p[1] + r, p[0] - r:p[0] + r].mean())
    calque = np.zeros((H, L), np.uint8)
    cv2.circle(calque, (cx, cy), r, 255, 2, cv2.LINE_AA)
    cv2.circle(calque, (cx, cy), r - 5, 255, 1, cv2.LINE_AA)
    txt = rng.choice(["PAYE", "VALIDE", "CERTIFIE", "APPROUVE", "RECU", "CONFORME"])
    ech = r / 75
    (tw, th), _b = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, ech, 1)
    cv2.putText(calque, txt, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_DUPLEX, ech, 255, 1, cv2.LINE_AA)
    rot = cv2.getRotationMatrix2D((cx, cy), rng.uniform(-25, 25), 1)
    calque = cv2.warpAffine(calque, rot, (L, H))
    alpha = (calque / 255.0 * rng.uniform(.65, .9))[..., None]
    encre = np.array(rng.choice([(40, 40, 170), (150, 70, 30), (60, 110, 40), (110, 50, 90)]), float)
    img[:] = (img * (1 - alpha) + encre * alpha).astype(np.uint8)
    return (cx - r - 2, cy - r - 2, 2 * r + 4, 2 * r + 4)


FONCTIONS = dict(zip(TYPES, [f_texte, f_remplacement, f_ajout, f_suppression]))


def falsifier(img, W, voulu, rng, donneur):
    """Tente le type voulu, sinon un autre. Retourne (image, masque, type)."""
    for t in [voulu] + [t for t in TYPES if t != voulu]:
        f = img.copy()
        box = FONCTIONS[t](f, W, rng, donneur)
        if box is None:
            continue
        x, y, w, h = box
        masque = np.zeros(img.shape[:2], np.uint8)
        zone = np.abs(f.astype(int) - img).max(2) > 12
        masque[y:y + h, x:x + w] = 255
        if zone[y:y + h, x:x + w].sum() >= 12:   # la modification est réelle
            return f, masque, t
    raise RuntimeError("aucune falsification possible")


# ------------------------------------- paires locales : harmoniser l'original
def jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def harmoniser(o, f, masque, transfo):
    """Applique à l'original la transformation que seule la version falsifiée avait subie."""
    hors = cv2.dilate(masque, np.ones((15, 15))) == 0
    ecart = lambda a: np.abs(a.astype(float) - f)[hors].mean()
    if transfo in ("luminosite", "contraste"):
        out = o.astype(float)
        for c in range(3):
            a, b = np.polyfit(o[..., c][hors][::7], f[..., c][hors][::7], 1)
            out[..., c] = a * o[..., c] + b
        return np.clip(out, 0, 255).astype(np.uint8)
    if transfo == "flou":
        return min((cv2.GaussianBlur(o, (0, 0), s) for s in np.arange(.3, 2.1, .1)), key=ecart)
    if transfo == "bruit":
        rng = np.random.default_rng(SEED)
        bruit = rng.normal(0, 1, o.shape)
        essais = (np.clip(o + s * bruit, 0, 255).astype(np.uint8) for s in np.arange(1, 25, .5))
        cible = (f.astype(float) - o)[hors].std()
        return min(essais, key=lambda a: abs((a.astype(float) - o)[hors].std() - cible))
    if transfo == "jpeg":
        return min((jpeg(o, q) for q in range(30, 96, 2)), key=ecart)
    if transfo == "rotation":
        g = lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
        M = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7)
        _, M = cv2.findTransformECC(g(f), g(o), M, cv2.MOTION_EUCLIDEAN, crit, hors.astype(np.uint8), 5)
        coin = [int(v) for v in np.median(f[:6, :6], (0, 1))]
        return cv2.warpAffine(o, M, (o.shape[1], o.shape[0]),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=coin)
    return o


# ---------------------------------------------------------------- assemblage
def lire(p, *a):
    img = cv2.imread(str(p), *a)
    if img is None:
        raise FileNotFoundError(p)
    return img


def construire(git, local, out, apercu):
    rng = random.Random(SEED)
    meta = pd.read_csv(git / "metadata.csv")
    orig = meta[meta.label == 0].sort_values("doc_id")
    fichiers = [git / "original" / Path(p.replace("\\", "/")).name for p in orig.image_path]
    types_doc = list(orig.doc_type)
    if apercu:
        ids = rng.sample(range(len(fichiers)), apercu)
    else:
        ids = range(len(fichiers))

    # découpage 70/15/15 par document, stratifié par gabarit
    split = {}
    for t in sorted(set(types_doc)):
        g = [i for i, d in enumerate(types_doc) if d == t]
        rng.shuffle(g)
        a, b = round(.7 * len(g)), round(.85 * len(g))
        split.update({i: "train" if k < a else "val" if k < b else "test" for k, i in enumerate(g)})

    if not apercu and out.exists():
        shutil.rmtree(out)
    for d in ("original", "forged", "masks"):
        (out / d).mkdir(parents=True, exist_ok=True)

    lignes, planche = [], []

    def ecrire(nom, o, f, masque, **info):
        q = rng.randint(80, 95)        # même qualité pour les deux images de la paire
        for d, im in (("original", o), ("forged", f)):
            cv2.imwrite(str(out / d / f"{nom}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, q])
        cv2.imwrite(str(out / "masks" / f"{nom}.png"), masque)
        for label, d in ((0, "original"), (1, "forged")):
            lignes.append(dict(
                image=f"{d}/{nom}.jpg", label=label, source_id=nom,
                mask=f"masks/{nom}.png" if label else "",
                **{**info, "forgery_type": info["forgery_type"] if label else "none"}))

    for n, i in enumerate(ids):
        o = lire(fichiers[i])
        d = lire(fichiers[rng.choice([j for j in range(len(fichiers)) if j != i and split[j] == split[i]])])
        f, masque, t = falsifier(o, mots(o), TYPES[n % 4], rng, (d, mots(d)))
        ecrire(f"git_{i:03d}", o, f, masque, doc_type=types_doc[i], origin="git",
               method="script", forgery_type=t, split=split[i])
        planche.append((o, f, masque, t))

    if apercu:
        vignettes = []
        for o, f, m, t in planche:
            ys, xs = np.nonzero(m)
            cx, cy = int(xs.mean()), int(ys.mean())
            x, y = min(max(cx - 110, 0), o.shape[1] - 220), min(max(cy - 55, 0), o.shape[0] - 110)
            a, b = (cv2.resize(im[y:y + 110, x:x + 220], None, fx=2, fy=2) for im in (o, f))
            ligne = np.hstack([a, np.full((220, 8, 3), 60, np.uint8), b])
            cv2.putText(ligne, t, (6, 214), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
            vignettes += [ligne, np.full((8, ligne.shape[1], 3), 60, np.uint8)]
        cv2.imwrite(str(out / "apercu.png"), np.vstack(vignettes))
        return

    labels = pd.read_csv(local / "labels.csv")
    for _, r in labels[labels.label == 1].iterrows():
        nom = r.document_source
        if nom in EXCLUS:
            continue
        o, f = lire(local / "originaux" / f"{nom}.jpg"), lire(local / "falsifies" / f"{nom}.jpg")
        m = lire(local / "masques" / f"{nom}.png", 0)
        m = np.where(m > 127, 255, 0).astype(np.uint8)
        o = harmoniser(o, f, m, r.transformation)
        ecrire(f"local_{nom}", o, f, m, doc_type=nom.rsplit("_", 1)[0], origin="local",
               method="manual", forgery_type=r.falsification, split="test_manual")

    pd.DataFrame(lignes).to_csv(out / "metadata.csv", index=False)
    df = pd.DataFrame(lignes)
    print(df.groupby(["split", "label"]).size().unstack())
    print(df[df.label == 1].forgery_type.value_counts())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--git-data", type=Path, required=True)
    p.add_argument("--local", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("dataset"))
    p.add_argument("--apercu", type=int, default=0)
    a = p.parse_args()
    construire(a.git_data, a.local, a.out, a.apercu)
