# VLMs légers pour juger des images

**Projet 7, option B.** Deux petits modèles vision-langage (VLM) regardent une image, lisent une phrase et notent de 1 à 5 si la phrase décrit bien l'image. On compare leurs notes en 16, 8 et 4 bits, puis avec celles d'un humain.

- **Équipe :** Sara Chatir, Mariyam Mghari et Abdelkader Labrouzi
- **Encadrant :** Pr. Mohammed El Hassouni
- **Rapport :** [`report/rapport.pdf`](report/rapport.pdf)
- **Présentation :** [`report/presentation.pptx`](report/presentation.pptx)
- **Vidéo de la démo :** [`demo/demo.mp4`](demo/demo.mp4)

## Résultats principaux

| Modèle | Précision | Bonnes décisions (phrases simples) | Pièges détectés | Mémoire | Temps par test | Corrélation avec l'humain |
|---|---|---|---|---|---|---|
| SmolVLM2-2.2B | 16 bits | 95 % | 61,2 % | 4,57 Go | 1,05 s | 0,73 |
| SmolVLM2-2.2B | 8 bits | 96 % | 59,2 % | 2,84 Go | 1,48 s | 0,73 |
| SmolVLM2-2.2B | 4 bits | 91 % | 67,3 % | 1,84 Go | 1,10 s | 0,70 |
| Qwen3-VL-2B | 16 bits | 93 % | 83,7 % | 4,09 Go | 0,12 s | 0,70 |
| Qwen3-VL-2B | 8 bits | 93 % | 81,6 % | 2,42 Go | 0,33 s | 0,70 |
| Qwen3-VL-2B | 4 bits | 89 % | 87,8 % | 1,68 Go | 0,15 s | 0,66 |

- **Qwen3-VL repère mieux les erreurs** : 41 pièges sur 49, contre 30 pour SmolVLM2. Il rejette aussi plus de phrases vraies.
- **Le passage en 8 bits** réduit la mémoire d'environ 40 %, sans perte visible sur nos tests.
- **Le passage en 4 bits** la réduit d'environ 60 %, mais le modèle rejette plus de phrases vraies.

![Pièges détectés par type](results/figure_pieges.png)

## Contenu du dépôt

| Dossier | Contenu |
|---|---|
| `notebooks/` | `01_preparation.ipynb` : données, tests et évaluation. `02_demo.ipynb` : démo |
| `src/` | `correlation.py` : comparaison avec l'humain. `figures.py` : figures du rapport |
| `configs/` | Paramètres des expériences |
| `data/` | Fiche des données et script de téléchargement |
| `results/` | Notes, tableaux et figures |
| `demo/` | Application Gradio et courte vidéo |
| `report/` | Rapport et présentation |
| `docs/` | Licences, fiche des modèles et réflexion éthique |

## Relancer les expériences

**Sur Kaggle** (GPU T4 x2, Internet activé, entrée « Flickr 8k Dataset » de adityajn105) :

1. Importer `notebooks/01_preparation.ipynb` et lancer les cellules de haut en bas. La mémoire est limitée à 12 Go dès la première cellule.
2. Importer `notebooks/02_demo.ipynb`, lancer la cellule, puis ouvrir le lien `gradio.live`.

**Sur un ordinateur, sans GPU** (tableaux et figures, à partir des notes enregistrées) :

```bash
pip install pandas scipy matplotlib
python src/correlation.py
python src/figures.py
```

## Licences

Voir [`docs/licences.md`](docs/licences.md). Les images de Flickr8k et les poids des modèles ne sont pas stockés comme fichiers de données dans ce dépôt.
