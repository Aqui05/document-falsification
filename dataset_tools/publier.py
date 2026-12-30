"""Publie le dataset sur Hugging Face (public).

  pip install datasets huggingface_hub pillow
  hf auth login                   # token avec droit d'écriture
  python publier.py TON_PSEUDO/documents-falsifies
"""
import sys
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict, Image
from huggingface_hub import DatasetCard

racine = Path("dataset").resolve()
df = pd.read_csv(racine / "metadata.csv").fillna("")
df["image"] = df.image.map(lambda p: str(racine / p))
df["mask"] = df["mask"].map(lambda p: str(racine / p) if p else None)

splits = {"train": "train", "validation": "val", "test": "test", "test_manual": "test_manual"}
ds = DatasetDict({
    nom: Dataset.from_pandas(df[df.split == s].drop(columns="split"), preserve_index=False)
    .cast_column("image", Image()).cast_column("mask", Image())
    for nom, s in splits.items()
})
print(ds)

if len(sys.argv) > 1:
    repo = sys.argv[1]
    ds.push_to_hub(repo, private=False)
    carte = DatasetCard.load(repo)   # conserve la configuration générée automatiquement
    carte.text = (Path(__file__).resolve().parent / "CARTE.md").read_text(encoding="utf-8")
    carte.push_to_hub(repo)
