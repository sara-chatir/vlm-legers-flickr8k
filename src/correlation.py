"""Compare les notes humaines avec les notes des deux VLMs (option B).

Lancer depuis la racine du dépôt : python src/correlation.py
Besoin de : pandas, scipy, matplotlib
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

R = Path(__file__).resolve().parent.parent / "results"
MODELES = {"smolvlm2": "SmolVLM2", "qwen3vl": "Qwen3-VL"}
VERSIONS = ["16bits", "8bits", "4bits"]

# 1. Réunir les notes humaines et les questions
notes = pd.read_csv(R / "notes_mariyam.csv").merge(pd.read_csv(R / "questions_humaines.csv"), on="id")

# 2. Retrouver la note de chaque modèle pour la même question
lignes = []
for court, nom in MODELES.items():
    for version in VERSIONS:
        faciles = pd.read_csv(R / f"{court}_{version}.csv")
        pieges = pd.read_csv(R / f"pieges_{court}_{version}.csv")
        valeurs = []
        for q in notes.itertuples():
            if q.categorie == "fausse":
                source = faciles.loc[q.ligne]
                phrase, note = source["legende"], source["note"]
            else:
                source = pieges.loc[q.ligne]
                phrase, note = source[q.categorie], source[f"note_{q.categorie}"]
            assert (source["image"], phrase) == (q.image, q.legende), f"Question {q.id} mal alignée"
            valeurs.append(note)
        notes[f"{court}_{version}"] = valeurs

        # 3. Corrélation de Spearman et écart moyen avec l'humain
        lignes.append({
            "modele": nom, "version": version,
            "correlation": round(spearmanr(notes["note"], valeurs)[0], 2),
            "ecart moyen": round((notes["note"] - valeurs).abs().mean(), 2)})

tableau = pd.DataFrame(lignes)
tableau.to_csv(R / "tableau_correlation.csv", index=False)
notes.to_csv(R / "notes_humain_et_modeles.csv", index=False)
print(len(notes), "questions notées")
print(tableau.to_string(index=False))

# 4. Figure : note moyenne par type de phrase
groupes = {"vraie": "Phrases vraies", "piege": "Pièges\n(un mot changé)", "fausse": "Phrases fausses"}
series = [("note", "Humain", "#2a78d6"), ("smolvlm2_16bits", "SmolVLM2", "#1baf7a"), ("qwen3vl_16bits", "Qwen3-VL", "#eda100")]
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
for i, (colonne, nom, couleur) in enumerate(series):
    moyennes = [notes[notes.categorie == g][colonne].mean() for g in groupes]
    x = [k + (i - 1) * 0.27 for k in range(len(groupes))]
    ax.bar(x, [m - 1 for m in moyennes], 0.25, bottom=1, color=couleur, label=nom)
    for a, m in zip(x, moyennes):
        ax.text(a, m + 0.06, f"{m:.1f}".replace(".", ","), ha="center", fontsize=10, color="#333333")
ax.set_xticks(range(len(groupes)), [f"{t}\nn = {(notes.categorie == g).sum()}" for g, t in groupes.items()])
ax.set_ylim(1, 5.5)
ax.set_yticks(range(1, 6))
ax.set_ylabel("Note moyenne (de 1 à 5)")
ax.set_title("Sur les pièges, les modèles sont plus sévères que l'humain", loc="left", fontsize=12, pad=30)
ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(length=0)
ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(R / "figure_humain_modeles.png")
