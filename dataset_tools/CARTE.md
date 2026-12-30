# Documents originaux et falsifiés (documents fictifs)

150 paires (300 images) pour la détection et la localisation de falsifications. Projet pédagogique.

| Split | Paires | Contenu |
|---|---|---|
| train / validation / test | 97 / 21 / 21 | 3 gabarits synthétiques (facture, attestation, formulaire), falsifications par script |
| test_manual | 11 | Autres mises en page, falsifications faites à la main |

Colonnes : `image`, `label` (0 original, 1 falsifié), `mask` (zone modifiée), `source_id`,
`doc_type`, `origin`, `method`, `forgery_type`.

## Construction
- Falsifications par script : chiffre remplacé, mot collé d'un autre document, tampon ajouté, mot effacé.
- Les deux images d'une paire reçoivent le même enregistrement JPEG final.
- Les transformations globales des paires manuelles sont aussi appliquées à l'original.

## Limites
- Peu de variété : trois gabarits pour l'apprentissage.
- `test_manual` est trop petit pour une mesure précise.
- Les masques du script sont des rectangles autour de la retouche.

## Crédits et droits
Les originaux synthétiques proviennent du générateur d'un membre du groupe (github.com/amour05/document-forgery-detection).
Certains documents de `test_manual` sont dérivés de modèles graphiques tiers : aucune licence de réutilisation n'est accordée sur ces modèles.
Ne pas utiliser pour produire de faux documents.
