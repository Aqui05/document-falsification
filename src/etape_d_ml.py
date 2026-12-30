"""Étape D : SVM et Random Forest sur les caractéristiques des patchs.

  python etape_d_ml.py            # réglage et scores sur la validation
  python etape_d_ml.py --final    # scores sur test et test_manual (une fois, à la fin)
"""
import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
FAMILLES = ("tex", "cnt", "hist", "fft", "bruit")


def scores(y, p, seuil):
    d = (p >= seuil).astype(int)
    return dict(accuracy=accuracy_score(y, d), precision=precision_score(y, d, zero_division=0),
                recall=recall_score(y, d), f1=f1_score(y, d), auc=roc_auc_score(y, p))


def meilleur_seuil(y, p):
    return max(np.unique(p), key=lambda s: f1_score(y, p >= s))


def seuil_document(y, p):
    """Équilibre les deux classes, pour éviter de tout déclarer falsifié."""
    return max(np.unique(p), key=lambda s: balanced_accuracy_score(y, p >= s))


def par_document(df, p):
    """Score d'un document = moyenne de ses 3 patchs les plus suspects."""
    g = df.assign(p=p).groupby(["source_id", "doc_label"]).p
    s = g.apply(lambda v: v.nlargest(3).mean()).reset_index()
    return s.doc_label.values, s.p.values


parser = argparse.ArgumentParser()
parser.add_argument("--final", action="store_true")
final = parser.parse_args().final

df = pd.read_csv("patchs/caracteristiques.csv")
cols = [c for c in df.columns if c.split("_")[0] in FAMILLES]
train, val = df[df.split == "train"], df[df.split == "validation"]
connus = val.label >= 0
Path("modeles").mkdir(exist_ok=True)

candidats = {
    "SVM": [make_pipeline(StandardScaler(), SVC(C=C, gamma=g, class_weight="balanced",
                                                probability=True, random_state=42))
            for C in (1, 10) for g in ("scale", 0.003)],
    "Random Forest": [RandomForestClassifier(500, min_samples_leaf=f, max_features=m,
                                             class_weight="balanced", n_jobs=-1, random_state=42)
                      for f in (1, 4) for m in ("sqrt", 0.2)],
}

resultats = []
if not final:
    for nom, essais in candidats.items():
        for m in essais:
            m.fit(train[cols], train.label)
        # choix du réglage : précision moyenne sur les patchs de validation
        m = max(essais, key=lambda m: average_precision_score(
            val[connus].label, m.predict_proba(val[connus][cols])[:, 1]))
        p = m.predict_proba(val[cols])[:, 1]
        sp = meilleur_seuil(val[connus].label, p[connus.values])
        yd, pd_ = par_document(val, p)
        sd = seuil_document(yd, pd_)
        joblib.dump(dict(modele=m, colonnes=cols, seuil_patch=sp, seuil_doc=sd),
                    f"modeles/{nom.replace(' ', '_')}.joblib")
        resultats.append(dict(modele=nom, niveau="patch", split="validation",
                              **scores(val[connus].label, p[connus.values], sp)))
        resultats.append(dict(modele=nom, niveau="document", split="validation",
                              **scores(yd, pd_, sd)))

    print("\nApport de chaque famille (Random Forest, AUC par patch en validation)")
    for fam in FAMILLES:
        c = [x for x in cols if x.startswith(fam + "_")]
        rf = RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=42)
        rf.fit(train[c], train.label)
        print(f"  {fam:6s} {roc_auc_score(val[connus].label, rf.predict_proba(val[connus][c])[:, 1]):.3f}")
else:
    for nom in candidats:
        k = joblib.load(f"modeles/{nom.replace(' ', '_')}.joblib")
        for split in ("test", "test_manual"):
            d = df[df.split == split]
            p = k["modele"].predict_proba(d[k["colonnes"]])[:, 1]
            ok = (d.label >= 0).values
            resultats.append(dict(modele=nom, niveau="patch", split=split,
                                  **scores(d[ok].label, p[ok], k["seuil_patch"])))
            resultats.append(dict(modele=nom, niveau="document", split=split,
                                  **scores(*par_document(d, p), k["seuil_doc"])))

out = pd.DataFrame(resultats)
out.to_csv(f"resultats_ml_{'final' if final else 'validation'}.csv", index=False)
print("\n" + out.round(3).to_string(index=False))
