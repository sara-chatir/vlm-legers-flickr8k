# Fiche des données

**Jeu :** Flickr8k, 8 091 photos de scènes du quotidien, avec 5 légendes en anglais par photo.
**Source :** Kaggle, [`adityajn105/flickr8k`](https://www.kaggle.com/datasets/adityajn105/flickr8k).
**Référence :** M. Hodosh, P. Young, J. Hockenmaier, *Framing Image Description as a Ranking Task*, JAIR 47, 2013.

## Ce que nous utilisons

| Étape | Contenu | Fichier |
|---|---|---|
| Sélection | 500 images, tirage fixe (`random_state=42`) | recréée par le code |
| Test simple | 50 images, 100 phrases (50 vraies, 50 fausses) | `results/paires_test.csv` |
| Test des pièges | 49 phrases vraies et 49 pièges | `results/pieges.csv` |
| Notes humaines | 50 phrases notées de 1 à 5 | `results/notes_mariyam.csv` |

Une phrase fausse est la légende d'une autre image. Un piège est une phrase vraie où un seul mot change : couleur, nombre, sujet ou action.

## Télécharger

```bash
pip install kagglehub pandas
python data/telecharger.py
```

Les images ne sont pas stockées dans Git.
