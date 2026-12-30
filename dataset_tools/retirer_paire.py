"""Retire une paire (original + falsifié) du dataset publié.
Prérequis : être connecté avec un token en écriture (hf auth login).
"""
from datasets import load_dataset
from huggingface_hub import DatasetCard

REPO = "Toby05/documents-falsifies"
PAIRE = "doc_074"      # paire d'entraînement, type « remplacement »

ds = load_dataset(REPO)
avant = sum(len(d) for d in ds.values())
ds = ds.filter(lambda i: i != PAIRE, input_columns="source_id")
apres = sum(len(d) for d in ds.values())
if (avant, apres) != (302, 300):
    raise SystemExit(f"Abandon : {avant} -> {apres} lignes (attendu 302 -> 300).")

texte = DatasetCard.load(REPO).text
ds.push_to_hub(REPO)
carte = DatasetCard.load(REPO)
carte.text = (texte.replace("151 paires (302 images)", "150 paires (300 images)")
                   .replace("98 / 21 / 21", "97 / 21 / 21"))
carte.push_to_hub(REPO)
print(ds)
