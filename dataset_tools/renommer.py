"""Donne un nom uniforme (doc_001, doc_002...) à tous les fichiers du dataset.

Usage (depuis le dossier qui contient dataset/) :
  python renommer.py            # aperçu, ne modifie rien
  python renommer.py --appliquer
L'origine reste disponible dans la colonne `origin` de metadata.csv.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--dataset", type=Path, default=Path("dataset"))
p.add_argument("--appliquer", action="store_true")
a = p.parse_args()

racine = a.dataset
df = pd.read_csv(racine / "metadata.csv").fillna("")
ids = sorted(df.source_id.unique())
if all(re.fullmatch(r"doc_\d{3}", i) for i in ids):
    raise SystemExit("Les fichiers sont déjà renommés.")

noms = {ancien: f"doc_{n:03d}" for n, ancien in enumerate(ids, 1)}
dossiers = {"original": ".jpg", "forged": ".jpg", "masks": ".png"}
plan = [(racine / d / f"{ancien}{ext}", racine / d / f"{nouveau}{ext}")
        for ancien, nouveau in noms.items() for d, ext in dossiers.items()]

# tout vérifier avant de toucher au moindre fichier
manquants = [str(s) for s, _ in plan if not s.exists()]
existants = [str(c) for _, c in plan if c.exists()]
if manquants or existants:
    raise SystemExit(f"Abandon. Manquants : {manquants[:5]} ; déjà présents : {existants[:5]}")

print(f"{len(plan)} fichiers à renommer. Exemples :")
for source, cible in plan[:3] + plan[-3:]:
    print(f"  {source.name:28s} -> {cible.parent.name}/{cible.name}")
if not a.appliquer:
    raise SystemExit("Aperçu seulement. Relance avec --appliquer.")

for source, cible in plan:
    source.rename(cible)


def nouveau_chemin(chemin, ancien):
    return chemin.replace(f"/{ancien}.", f"/{noms[ancien]}.") if chemin else ""


for col in ("image", "mask"):
    df[col] = [nouveau_chemin(c, i) for c, i in zip(df[col], df.source_id)]
df["source_id"] = df.source_id.map(noms)
df.to_csv(racine / "metadata.csv", index=False)
pd.DataFrame(noms.items(), columns=["ancien", "nouveau"]).to_csv("correspondance_noms.csv", index=False)
print("Terminé. metadata.csv mis à jour, correspondance dans correspondance_noms.csv")
