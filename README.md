# Comparaison CNN from scratch vs ResNet18 — Animals-10

## 1. Présentation du projet

Ce projet, réalisé dans le cadre du Master IA, compare deux approches de classification d’images sur le dataset Animals-10 :

- Un réseau de neurones convolutif (CNN) entraîné entièrement à partir de zéro.
- ResNet18 pré-entraîné sur ImageNet, adapté à la classification des dix classes d’Animals-10 par transfert d’apprentissage.

L’objectif est de comparer leurs performances, leur convergence et leur coût d’entraînement.

## 2. Dataset

Le jeu de données Animals-10 contient dix catégories d’animaux :

Chien, cheval, éléphant, papillon, poule, chat, vache, mouton, araignée et écureuil.

Le protocole utilise une séparation stratifiée et reproductible :

- Entraînement : 70 %
- Validation : 15 %
- Test : 15 %
- Graine aléatoire : 42

Les fichiers `split.csv` et `class_to_idx.json` sont conservés dans `artifacts/`.

## 3. Méthodologie

Les deux familles de modèles utilisent les mêmes partitions et une résolution d’image de 224 × 224 pixels.

Quatre expériences sont réalisées :

| Modèle | Optimiseur |
|---|---|
| CNN entraîné de zéro | SGD |
| CNN entraîné de zéro | Adam |
| ResNet18 pré-entraîné | SGD |
| ResNet18 pré-entraîné | Adam |

Les performances sont suivies à l’aide de la perte, de l’accuracy et des métriques macro de précision, rappel et F1.

La sélection des modèles repose sur le F1 macro de validation. Le jeu de test est réservé à l’évaluation finale.

## 4. Résultats principaux

Les configurations retenues sont CNN + Adam et ResNet18 + SGD.

| Modèle retenu | Accuracy test | F1 macro test |
|---|---:|---:|
| CNN + Adam | 67,20 % | 64,25 % |
| ResNet18 + SGD | 97,02 % | 96,64 % |

ResNet18 obtient de meilleures performances sur le jeu de test. Les résultats détaillés, les courbes et les matrices de confusion sont disponibles dans `results/`.

## 5. Organisation du dépôt

- `CNN_Animals10_Comparaison_Transfert_Apprentissage.ipynb` : préparation des données, entraînement et évaluation.
- `artifacts/` : partition du dataset et correspondance des classes.
- `results/` : historiques, tableaux et figures.
- `requirements.txt` : dépendances du projet.
- `.gitignore` : fichiers exclus du dépôt.

Les checkpoints des modèles et les données brutes ne sont pas publiés. Ils peuvent être régénérés en exécutant les expériences dans le notebook.

## 6. Reproductibilité

Le notebook précise les paramètres, les partitions et les étapes nécessaires pour reproduire les expériences. La graine aléatoire utilisée pour la séparation des données est fixée à 42.

## 7. Limites et perspectives

Les résultats reposent sur une seule graine expérimentale. Des répétitions avec plusieurs graines permettraient de mieux mesurer la variabilité des performances.

Des pistes d’amélioration incluent l’ajustement des hyperparamètres, l’augmentation des données et l’étude du fine-tuning progressif de ResNet18.

## 8. Exécution

Consulter le notebook `CNN_Animals10_Comparaison_Transfert_Apprentissage.ipynb` pour suivre les étapes de préparation, d’entraînement et d’évaluation.

**Projet réalisé dans le cadre du Master IA — Cohorte de mars.**
