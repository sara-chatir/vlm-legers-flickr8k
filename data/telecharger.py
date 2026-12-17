"""Télécharge Flickr8k et recrée la sélection de 500 images du projet."""
from pathlib import Path

import kagglehub
import pandas as pd

dossier = Path(kagglehub.dataset_download("adityajn105/flickr8k"))
legendes = pd.read_csv(next(dossier.rglob("captions.txt")))

noms = legendes["image"].drop_duplicates().sample(500, random_state=42)
selection = legendes[legendes["image"].isin(noms)].reset_index(drop=True)

sortie = Path(__file__).resolve().parent / "flickr8k_500.csv"
selection.to_csv(sortie, index=False)
print("Images dans :", dossier)
print(selection["image"].nunique(), "images choisies, liste dans", sortie)
