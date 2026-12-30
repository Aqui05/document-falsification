# Détection de falsifications dans des images de documents

Projet du cours d'intelligence artificielle (Master 1 GL, IFRI). Comparaison de quatre modèles
(SVM, Random Forest, CNN, ResNet50) et carte des zones suspectes.

**Prototype pédagogique : ne pas l'utiliser pour contrôler de vrais documents.**

- Dataset : https://huggingface.co/datasets/Toby05/documents-falsifies (150 paires)
- Modèles : https://huggingface.co/Toby05/detection-falsification-modeles

## Organisation
| Dossier | Contenu |
|---|---|
| `src/` | Étapes B (patchs), C (caractéristiques), D (SVM, RF), E (CNN, ResNet50), G (cartes) |
| `notebooks/` | `01_entrainement`, `02_publier_modeles`, `03_verifier_document` |
| `dataset_tools/` | Construction, renommage et publication du dataset |
| `resultats/` | Scores et exemples de cartes |

## Reproduire
Le plus simple : ouvrir `notebooks/01_entrainement.ipynb` dans Colab avec un GPU, puis « Tout exécuter ».

En local (depuis la racine du dépôt) :
```bash
pip install -r requirements.txt
python src/etape_b_patchs.py
python src/etape_c_caracteristiques.py
python src/etape_d_ml.py            # validation ; --final pour le test
python src/etape_e_dl.py            # validation ; --final pour le test
python src/etape_g_carte.py --image mon_document.jpg
```

## Résultats sur `test` (42 images, par document)
| Modèle | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| CNN | 0,79 | 0,71 | 0,75 | 0,81 |
| ResNet50 | 0,78 | 0,67 | 0,72 | 0,76 |
| Random Forest | 0,92 | 0,52 | 0,67 | 0,69 |
| SVM | 0,69 | 0,43 | 0,53 | 0,65 |

![Tampon ajouté, détecté](resultats/figures/test_doc_007_falsifie.png)
![Mot remplacé, manqué](resultats/figures/test_doc_022_falsifie.png)

