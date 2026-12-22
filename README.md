# Comparaison d’un CNN entraîné de zéro et du transfert d’apprentissage avec ResNet18 sur Animals-10

**Devoir de Master IA — Cohorte de mars**

## 1. Présentation du projet

Ce projet consiste à comparer deux approches d’apprentissage profond pour la classification d’images sur le jeu de données Animals-10 :

- Un réseau de neurones convolutif (CNN) entraîné entièrement de zéro.
- Un modèle ResNet18 pré-entraîné sur ImageNet, adapté à la classification des dix catégories d’Animals-10 par transfert d’apprentissage.

L’objectif est d’étudier leurs performances, leur convergence, leur capacité de généralisation et leur coût d’entraînement.

Quatre expériences sont réalisées en combinant deux architectures et deux optimiseurs : SGD et Adam.

## 2. Jeu de données Animals-10

Le dataset Animals-10 contient dix catégories d’animaux :

| Classe originale | Classe en français |
|---|---|
| cane | Chien |
| cavallo | Cheval |
| elefante | Éléphant |
| farfalla | Papillon |
| gallina | Poule |
| gatto | Chat |
| mucca | Vache |
| pecora | Mouton |
| ragno | Araignée |
| scoiattolo | Écureuil |

Le corpus contient **26 179 images** réparties entre ces dix catégories.

### 2.1 Source et téléchargement

- **Source :** Kaggle — Animals-10.
- **Archive téléchargée :** `archive.zip`.
- **Méthode :** téléchargement manuel depuis Kaggle.
- **Date et heure du téléchargement :** 19 décembre 2026 à 10 h.
- **Version du dataset :** aucun numéro de version n’a été identifié sur la page Kaggle au moment du téléchargement.
- **Indicateur affiché sur la page :** Usability 10.00.

L’archive a été extraite localement pour préparer les images. Le corpus original et l’archive ZIP ne sont pas inclus dans ce dépôt GitHub.

### 2.2 Préparation des données

Les images ont été vérifiées avant la création des partitions. Aucune image corrompue n’a été détectée lors de la vérification effectuée.

Les données ont été réparties de manière stratifiée afin de conserver les proportions des classes :

| Partition | Proportion | Nombre d’images |
|---|---:|---:|
| Entraînement | 70 % | 18 325 |
| Validation | 15 % | 3 927 |
| Test | 15 % | 3 927 |
| **Total** | **100 %** | **26 179** |

La graine aléatoire utilisée est **42**.

Les fichiers `split.csv` et `class_to_idx.json`, enregistrés dans le dossier `artifacts/`, permettent de documenter et de reproduire cette répartition.

Les transformations appliquées aux données d’entraînement comprennent :

- Recadrage et redimensionnement aléatoires à 224 × 224 pixels.
- Retournement horizontal aléatoire.
- Conversion en tenseur.
- Normalisation.

Les données de validation et de test utilisent un prétraitement déterministe, sans augmentation aléatoire.

## 3. Environnement technique

Les expériences ont été réalisées sur **Google Colab**, avec un GPU NVIDIA Tesla T4.

### 3.1 Versions des bibliothèques

| Composant | Version |
|---|---|
| Python | 3.13.18 |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| NumPy | 2.4.6 |
| Matplotlib | 3.10.0 |
| Pillow | 13.0.0 |
| Scikit-learn | 1.6.1 |

### 3.2 Configuration matérielle et expérimentale

- Environnement : Google Colab.
- GPU : NVIDIA Tesla T4.
- Accélérateur utilisé : CUDA (`cuda`).
- Version CUDA associée aux compilations PyTorch/Torchvision : 13.0.
- Taille des images : 224 × 224 pixels.
- Batch size : 32.
- Graine aléatoire : 42.
- Nombre maximal d’époques : 10.
- Patience d’arrêt anticipé : 3.
- Weight decay : 0.0001.

### 3.3 Installation des dépendances

Les dépendances principales sont listées dans le fichier `requirements.txt`.

Pour installer PyTorch et Torchvision avec une prise en charge GPU, il est nécessaire de suivre les instructions officielles correspondant à l'environnement utilisé :

https://pytorch.org/get-started/locally/

Les autres dépendances peuvent être installées avec :

```bash
pip install -r requirements.txt
```

La disponibilité de CUDA dépend du matériel et de la configuration de l'environnement d'exécution.

## 4. Architectures étudiées

### 4.1 CNN entraîné de zéro

Un réseau convolutif personnalisé a été construit et initialisé avec des poids aléatoires.

Il comporte quatre blocs convolutifs comprenant des couches de convolution, de normalisation BatchNorm, des activations ReLU et des opérations de MaxPooling.

La tête de classification utilise un Adaptive Average Pooling, des couches entièrement connectées et du Dropout pour limiter le surapprentissage.

Le nombre de paramètres entraînables est de **423 082**.

### 4.2 Transfert d’apprentissage avec ResNet18

Le modèle ResNet18 utilise les poids pré-entraînés `ResNet18_Weights.IMAGENET1K_V1`.

La couche de classification finale a été remplacée afin de prédire les dix classes d’Animals-10.

Tous les paramètres du modèle ont été rendus entraînables : il s’agit donc d’un fine-tuning complet.

Les couches BatchNorm sont conservées et fonctionnent selon le mode entraînement ou évaluation du modèle.

Le nombre de paramètres entraînables est de **11 181 642**.

## 5. Protocole expérimental

Quatre expériences indépendantes ont été réalisées :

| Expérience | Architecture | Optimiseur |
|---|---|---|
| CNN_SGD | CNN entraîné de zéro | SGD |
| CNN_Adam | CNN entraîné de zéro | Adam |
| ResNet18_SGD | ResNet18 pré-entraîné | SGD |
| ResNet18_Adam | ResNet18 pré-entraîné | Adam |

Les taux d’apprentissage initiaux sont :

| Expérience | Learning rate initial |
|---|---:|
| CNN_SGD | 0.01 |
| CNN_Adam | 0.001 |
| ResNet18_SGD | 0.001 |
| ResNet18_Adam | 0.0001 |

Un scheduler `ReduceLROnPlateau` est utilisé pour réduire le taux d’apprentissage lorsque le F1-score macro de validation cesse de s’améliorer.

Les performances sont évaluées à chaque époque à l’aide de la loss, de l’accuracy, de la précision macro, du rappel macro et du F1-score macro.

Le meilleur checkpoint de chaque expérience est sauvegardé selon le F1-score macro obtenu sur l’ensemble de validation.

Le jeu de test est conservé pour l’évaluation finale des configurations sélectionnées.

## 6. Résultats des quatre expériences

Les résultats obtenus sur l’ensemble de validation sont présentés ci-dessous.

| Expérience | Paramètres entraînables | Meilleure époque | F1-score macro validation | Durée |
|---|---:|---:|---:|---:|
| CNN_SGD | 423 082 | 9 | 53.70 % | 27 min 51 s |
| CNN_Adam | 423 082 | 10 | 63.49 % | 29 min 12 s |
| ResNet18_SGD | 11 181 642 | 4 | 96.85 % | 21 min 11 s |
| ResNet18_Adam | 11 181 642 | 9 | 96.55 % | 30 min 13 s |

Le CNN entraîné de zéro obtient son meilleur résultat avec Adam, tandis que ResNet18 obtient son meilleur résultat avec SGD.

Les configurations sélectionnées pour l’évaluation finale sont donc :

- **CNN_Adam** pour la famille CNN.
- **ResNet18_SGD** pour la famille ResNet18.

## 7. Évaluation finale sur le jeu de test

Les deux configurations sélectionnées ont été évaluées sur le même jeu de test, qui n’a pas servi à choisir les modèles.

| Métrique | CNN avec Adam | ResNet18 avec SGD |
|---|---:|---:|
| Loss | 0.9738 | 0.1106 |
| Accuracy | 67.20 % | 97.02 % |
| Précision macro | 67.60 % | 96.79 % |
| Rappel macro | 62.80 % | 96.54 % |
| F1-score macro | 64.25 % | 96.64 % |

ResNet18 obtient un F1-score macro supérieur de **32.40 points de pourcentage** à celui du CNN entraîné de zéro.

Les matrices de confusion et les graphiques associés sont disponibles dans le dossier `results/`.

Les rapports de classification par classe permettent également d’examiner les performances sur chacune des dix catégories.

## 8. Analyse et interprétation

Les résultats montrent une différence importante entre les deux approches. Le CNN entraîné de zéro atteint un F1-score macro de validation de 63.49 % avec Adam, contre 96.85 % pour ResNet18 avec SGD. Cette différence suggère que les caractéristiques visuelles apprises pendant le pré-entraînement sur ImageNet apportent un avantage important pour la classification des animaux.

Le choix de l’optimiseur influence également les résultats. Adam améliore les performances du CNN par rapport à SGD, tandis que SGD obtient le meilleur résultat pour ResNet18. Le transfert d’apprentissage permet ici d’obtenir de meilleures performances avec un temps d’entraînement inférieur dans la configuration sélectionnée.

L’analyse des erreurs de classification permet d’identifier des difficultés liées à la qualité des images, aux occlusions, aux arrière-plans complexes, aux ressemblances visuelles entre certaines catégories et à la présence éventuelle d’images ambiguës. Ces observations doivent être distinguées des hypothèses sur les causes des erreurs. Les résultats restent néanmoins limités par l’utilisation d’une seule graine aléatoire et d’une seule partition du dataset.

## 9. Analyse qualitative des erreurs

Une analyse qualitative de cinq erreurs de classification par modèle a été réalisée.

Pour chaque exemple, les informations suivantes sont étudiées :

- Le modèle utilisé.
- Le chemin de l’image.
- La classe réelle.
- La classe prédite.
- La cause visuelle observée.
- Une explication possible à vérifier.
- Une piste d’amélioration.

Les résultats de cette analyse sont conservés dans le fichier `error_analysis_to_complete.csv`.

Les images illustrant les erreurs sont également disponibles dans le dossier `results/`.

## 10. Structure du dépôt

```text
cnn-animals10-DoambaLoryHesdrie/
│
├── CNN_Animals10_Comparaison_Transfert_Apprentissage.ipynb
├── README.md
├── requirements.txt
├── .gitignore
│
├── artifacts/
│   ├── split.csv
│   └── class_to_idx.json
│
└── results/
    ├── experiments_summary.csv
    ├── test_summary.csv
    ├── CNN_SGD_history.csv
    ├── CNN_Adam_history.csv
    ├── ResNet18_SGD_history.csv
    ├── ResNet18_Adam_history.csv
    ├── CNN_SGD_curves.png
    ├── CNN_Adam_curves.png
    ├── ResNet18_SGD_curves.png
    ├── ResNet18_Adam_curves.png
    ├── CNN_confusion_matrix.png
    ├── ResNet18_confusion_matrix.png
    ├── CNN_five_errors_to_review.png
    ├── ResNet18_five_errors_to_review.png
    └── error_analysis_to_complete.csv
```

Les checkpoints des modèles (`.pth`) sont conservés localement et ne sont pas publiés sur GitHub en raison de leur taille. Ils peuvent être régénérés en exécutant les expériences.

## 11. Reproduire les expériences

Pour reproduire le projet :

1. Cloner le dépôt GitHub.
2. Installer les dépendances nécessaires dans un environnement compatible avec les versions indiquées.
3. Télécharger manuellement le dataset Animals-10 depuis Kaggle.
4. Extraire l’archive et placer le dossier `raw-img` dans `data/animals10/`, ou adapter la variable `DATA_ROOT` dans le notebook.
5. Ouvrir le notebook sur Google Colab ou dans un environnement Jupyter compatible.
6. Sélectionner un GPU si disponible.
7. Exécuter les cellules dans l’ordre pour préparer les données, entraîner les quatre configurations et réaliser l’évaluation finale.

Les fichiers de partitionnement et de correspondance des classes sont disponibles dans `artifacts/`.

## 12. Limites et perspectives d’amélioration

Cette étude présente certaines limites :

- Les expériences reposent sur une seule graine aléatoire.
- Le budget d’entraînement est limité à dix époques.
- Les performances peuvent varier selon la partition et les conditions matérielles.
- Le fine-tuning complet de ResNet18 entraîne un nombre de paramètres nettement supérieur à celui du CNN personnalisé.

Plusieurs améliorations sont envisageables : répéter les expériences avec plusieurs graines, tester d’autres architectures pré-entraînées, effectuer une recherche plus approfondie des hyperparamètres, comparer le fine-tuning complet avec le gel de certaines couches et analyser plus systématiquement les erreurs de classification.

## 13. Conclusion

Cette comparaison met en évidence l’intérêt du transfert d’apprentissage pour la classification d’images sur Animals-10.

ResNet18 pré-entraîné sur ImageNet, optimisé avec SGD, obtient les meilleures performances avec un F1-score macro de 96.64 % sur le jeu de test, contre 64.25 % pour le CNN entraîné de zéro avec Adam.

Dans les conditions expérimentales étudiées, le transfert d’apprentissage constitue donc l’approche la plus performante pour cette tâche.

---

**Projet réalisé dans le cadre du devoir de Master IA — Cohorte de mars.**
