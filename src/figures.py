"""Figures du rapport. Lancer depuis la racine du dépôt : python src/figures.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).resolve().parent.parent / "results"
MODELES = [("smolvlm2", "SmolVLM2", "#1baf7a"), ("qwen3vl", "Qwen3-VL", "#eda100")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})


def barres(ax, groupes, valeurs, format_):
    """Barres groupées : une couleur par modèle, valeur écrite au-dessus."""
    for i, (court, nom, couleur) in enumerate(MODELES):
        x = [k + (i - 0.5) * 0.36 for k in range(len(groupes))]
        ax.bar(x, valeurs[court], 0.34, color=couleur, label=nom)
        for a, v in zip(x, valeurs[court]):
            ax.text(a, v + max(max(l) for l in valeurs.values()) * 0.015, format_(v), ha="center", color="#333333")
    ax.set_xticks(range(len(groupes)), groupes)
    ax.tick_params(length=0)
    ax.set_yticks([])


# Figure 1 : pièges détectés par type (16 bits)
tables = {c: pd.read_csv(R / f"tableau_pieges_{c}.csv").iloc[0] for c, _, _ in MODELES}
nombres = pd.read_csv(R / "pieges.csv")["type"].value_counts()
types = ["action", "couleur", "nombre", "sujet"]
fig, ax = plt.subplots(figsize=(7, 3.3), dpi=180)
barres(ax, [f"{t.capitalize()}\n({nombres[t]} pièges)" for t in types] + [f"Total\n({nombres.sum()} pièges)"],
       {c: [t[f"pièges {k} (%)"] for k in types] + [t["pièges détectés (%)"]] for c, t in tables.items()},
       lambda v: f"{v:.0f} %")
ax.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02))
fig.tight_layout()
fig.savefig(R / "figure_pieges.png")

# Figure 2 : mémoire selon la précision
fig, ax = plt.subplots(figsize=(7, 2.9), dpi=180)
barres(ax, ["16 bits", "8 bits", "4 bits"],
       {c: list(pd.read_csv(R / f"tableau_{c}.csv")["mémoire (Go)"]) for c, _, _ in MODELES},
       lambda v: f"{v:.2f} Go".replace(".", ","))
ax.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02))
fig.tight_layout()
fig.savefig(R / "figure_memoire.png")
