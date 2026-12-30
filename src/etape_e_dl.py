"""Étape E : CNN simple et ResNet50 (transfer learning) sur les mêmes patchs.

  python etape_e_dl.py            # entraînement et scores sur la validation
  python etape_e_dl.py --modeles CNN   # réentraîne un seul modèle
  python etape_e_dl.py --final    # scores sur test et test_manual (une fois, à la fin)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from tensorflow import keras
from tensorflow.keras import layers

LOT, TAILLE = 64, 128
MODELES = Path("modeles_dl")
keras.utils.set_random_seed(42)


# --- mêmes mesures qu'à l'étape D, pour comparer à armes égales ---------------
def scores(y, p, seuil):
    d = (p >= seuil).astype(int)
    return dict(accuracy=accuracy_score(y, d), precision=precision_score(y, d, zero_division=0),
                recall=recall_score(y, d), f1=f1_score(y, d), auc=roc_auc_score(y, p))


def seuil_patch(y, p):
    return float(max(np.unique(p), key=lambda s: f1_score(y, p >= s)))


def seuil_document(y, p):
    return float(max(np.unique(p), key=lambda s: balanced_accuracy_score(y, p >= s)))


def par_document(df, p):
    g = df.assign(p=p).groupby(["source_id", "doc_label"]).p
    s = g.apply(lambda v: v.nlargest(3).mean()).reset_index()
    return s.doc_label.values, s.p.values


# --- données -----------------------------------------------------------------
def lire(chemin, label):
    img = tf.io.decode_png(tf.io.read_file(chemin), channels=3)
    img.set_shape((TAILLE, TAILLE, 3))
    return tf.cast(img, tf.float32), label


def augmenter(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 15)
    img = tf.image.random_contrast(img, .9, 1.1)
    return tf.clip_by_value(img, 0, 255), label


def jeu(df, entrainement=False):
    chemins = ("patchs/" + df.chemin).values
    d = tf.data.Dataset.from_tensor_slices((chemins, df.label.values.astype("float32")))
    if entrainement:
        d = d.shuffle(len(df), seed=42)
    d = d.map(lire, num_parallel_calls=tf.data.AUTOTUNE)
    if entrainement:
        d = d.map(augmenter, num_parallel_calls=tf.data.AUTOTUNE)
    return d.batch(LOT).prefetch(tf.data.AUTOTUNE)


@keras.utils.register_keras_serializable()
class PasseHaut(layers.Layer):
    """Image + écart à sa moyenne locale (fait ressortir bords et grain)."""

    def call(self, x):
        x = x / 255.0
        residu = x - tf.nn.avg_pool2d(x, 3, 1, "SAME")
        return tf.concat([x - 0.5, residu * 10.0], axis=-1)


# --- modèles -----------------------------------------------------------------
def cnn():
    x = entree = keras.Input((TAILLE, TAILLE, 3))
    x = PasseHaut()(x)
    for n in (32, 64, 128, 256):
        x = layers.Conv2D(n, 3, padding="same", use_bias=False)(x)
        x = layers.GroupNormalization(groups=8)(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    # max + moyenne : une petite retouche ne doit pas être diluée
    x = layers.Concatenate()([layers.GlobalAveragePooling2D()(x), layers.GlobalMaxPooling2D()(x)])
    x = layers.Dropout(.4)(x)
    return keras.Model(entree, layers.Dense(1, activation="sigmoid")(x), name="CNN")


def resnet():
    base = keras.applications.ResNet50(include_top=False, weights="imagenet",
                                       input_shape=(TAILLE, TAILLE, 3))
    base.trainable = False
    entree = keras.Input((TAILLE, TAILLE, 3))
    x = keras.applications.resnet50.preprocess_input(entree)
    x = base(x, training=False)
    x = layers.Concatenate()([layers.GlobalAveragePooling2D()(x), layers.GlobalMaxPooling2D()(x)])
    x = layers.Dropout(.4)(x)
    return keras.Model(entree, layers.Dense(1, activation="sigmoid")(x), name="ResNet50"), base


def entrainer(m, train, val, poids, taux, epoques, patience=6):
    m.compile(keras.optimizers.Adam(taux), "binary_crossentropy",
              metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")])
    stop = keras.callbacks.EarlyStopping("val_pr_auc", mode="max", patience=patience,
                                         restore_best_weights=True)
    m.fit(train, validation_data=val, epochs=epoques, class_weight=poids,
          callbacks=[stop], verbose=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--modeles", nargs="+", default=["CNN", "ResNet50"],
                        choices=["CNN", "ResNet50"])
    args = parser.parse_args()
    final = args.final
    df = pd.read_csv("patchs/patchs.csv")
    resultats = []

    if not final:
        MODELES.mkdir(exist_ok=True)
        train, val = df[df.split == "train"], df[df.split == "validation"]
        connus = (val.label >= 0).values
        n0, n1 = (train.label == 0).sum(), (train.label == 1).sum()
        poids = {0: len(train) / (2 * n0), 1: len(train) / (2 * n1)}
        t, v = jeu(train, True), jeu(val[connus])
        for nom in args.modeles:
            print(f"\n===== {nom} =====")
            if nom == "CNN":
                m = cnn()
                entrainer(m, t, v, poids, 1e-3, 80, patience=20)
            else:
                m, base = resnet()
                entrainer(m, t, v, poids, 1e-3, 10)          # phase 1 : corps gelé
                base.trainable = True
                for c in base.layers:                        # phase 2 : dernier bloc
                    c.trainable = c.name.startswith("conv5") and "_bn" not in c.name
                entrainer(m, t, v, poids, 1e-5, 20)
            p = m.predict(jeu(val), verbose=0).ravel()
            sp = seuil_patch(val[connus].label, p[connus])
            yd, pd_ = par_document(val, p)
            sd = seuil_document(yd, pd_)
            m.save(MODELES / f"{nom}.keras")
            (MODELES / f"{nom}_seuils.json").write_text(json.dumps({"patch": sp, "doc": sd}))
            resultats.append(dict(modele=nom, niveau="patch", split="validation",
                                  **scores(val[connus].label, p[connus], sp)))
            resultats.append(dict(modele=nom, niveau="document", split="validation",
                                  **scores(yd, pd_, sd)))
    else:
        for nom in ("CNN", "ResNet50"):
            m = keras.models.load_model(MODELES / f"{nom}.keras")
            s = json.loads((MODELES / f"{nom}_seuils.json").read_text())
            for split in ("test", "test_manual"):
                d = df[df.split == split]
                p = m.predict(jeu(d), verbose=0).ravel()
                ok = (d.label >= 0).values
                resultats.append(dict(modele=nom, niveau="patch", split=split,
                                      **scores(d[ok].label, p[ok], s["patch"])))
                resultats.append(dict(modele=nom, niveau="document", split=split,
                                      **scores(*par_document(d, p), s["doc"])))

    out = pd.DataFrame(resultats)
    fichier = Path(f"resultats_dl_{'final' if final else 'validation'}.csv")
    if not final and fichier.exists():       # garde les modèles non réentraînés
        ancien = pd.read_csv(fichier)
        out = pd.concat([ancien[~ancien.modele.isin(args.modeles)], out], ignore_index=True)
    out.to_csv(fichier, index=False)
    print("\n" + out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
