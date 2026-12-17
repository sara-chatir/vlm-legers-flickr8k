# Fiche des modèles

Nous n'avons entraîné aucun modèle. Nous utilisons deux modèles existants, en inférence seulement.

| | SmolVLM2-2.2B-Instruct | Qwen3-VL-2B-Instruct |
|---|---|---|
| Créateur | Hugging Face | Équipe Qwen (Alibaba) |
| Taille | Environ 2 milliards de paramètres | Environ 2 milliards de paramètres |
| Mémoire mesurée (16 / 8 / 4 bits) | 4,57 / 2,84 / 1,84 Go | 4,09 / 2,42 / 1,68 Go |
| Temps mesuré (16 / 8 / 4 bits) | 1,05 / 1,48 / 1,10 s | 0,12 / 0,33 / 0,15 s |
| Licence | Apache 2.0 | Apache 2.0 |

## Usage prévu

Noter de 1 à 5 si une phrase en anglais décrit bien une image, dans un cadre d'étude.

## Comment la note est calculée

On demande : « Does this caption correctly describe the image? Answer only Yes or No. » On lit la probabilité des mots Yes et No, puis :

`note = 1 + 4 × P(Yes) / (P(Yes) + P(No))`

## Limites connues

- SmolVLM2 laisse passer des erreurs sur le sujet (homme ou femme, garçon ou fille) : 41 % de ces pièges détectés en 16 bits.
- Qwen3-VL est sévère : il rejette 14 % des phrases vraies du test des pièges.
- Les tests portent sur des phrases en anglais et sur 50 images seulement.

## Usages à éviter

Ne pas utiliser ces notes pour une décision qui touche une personne, ni sans contrôle humain.
