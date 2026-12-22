# Comparaison entre un CNN entraîné de zéro et le transfert d’apprentissage avec ResNet18 sur Animals-10

**Niveau :** Master IA – Cohorte de mars  
**Dataset :** Animals-10  
**Projet :** Classification d’images en 10 classes  
**Framework :** PyTorch  
**Environnement d’exécution :** Google Colab avec GPU NVIDIA Tesla T4

## Présentation vidéo

La vidéo présente le déroulement du projet, les architectures utilisées, les quatre expériences réalisées, les résultats obtenus ainsi que les principales conclusions.

[Accéder à la vidéo de présentation sur Google Drive](https://drive.google.com/drive/folders/169cFCCRER7Va6kXbISyfEb57l9hiHsut)
---

## 1. Présentation du projet

Ce projet a pour objectif de comparer deux approches de classification d’images :

- Un réseau de neurones convolutif (CNN) construit et entraîné entièrement à partir de zéro.
- Un modèle ResNet18 pré-entraîné sur ImageNet, utilisé dans une approche de transfert d’apprentissage (*Transfer Learning*).

Les deux approches sont évaluées sur le dataset Animals-10, qui contient des images réparties en dix catégories d’animaux.

L’objectif est d’étudier les différences entre ces deux méthodes en matière de performances de classification, de convergence, de capacité de généralisation et de coût d’entraînement.

Pour rendre la comparaison plus complète, deux optimiseurs sont testés pour chaque architecture :

- SGD avec momentum ;
- Adam.

Cela donne quatre expériences indépendantes :

1. CNN + SGD ;
2. CNN + Adam ;
3. ResNet18 + SGD ;
4. ResNet18 + Adam.

Les expériences sont comparées à partir des métriques calculées sur l’ensemble des prédictions, et non à partir d’une moyenne des métriques calculées par batch.

---

## 2. Présentation du dataset Animals-10

Le dataset Animals-10 est un ensemble d’images destiné à la classification d’animaux.

Il comporte les dix classes suivantes :

| Nom du dossier | Classe utilisée dans le projet |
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

Le corpus utilisé contient **26 179 images**.

### 2.1 Répartition des images

| Classe | Nombre d’images |
|---|---:|
| Chien | 4 863 |
| Cheval | 2 623 |
| Éléphant | 1 446 |
| Papillon | 2 112 |
| Poule | 3 098 |
| Chat | 1 668 |
| Vache | 1 866 |
| Mouton | 1 820 |
| Araignée | 4 821 |
| Écureuil | 1 862 |
| **Total** | **26 179** |

Le dataset présente un déséquilibre entre les classes. Les catégories Chien et Araignée sont notamment plus représentées que la classe Éléphant.

Ce déséquilibre justifie l’utilisation de métriques complémentaires à l’accuracy, notamment la précision, le rappel et le F1-score macro.

### 2.2 Source et version du dataset

Le dataset a été téléchargé manuellement depuis Kaggle le **19 décembre 2026 à 10 h**.

Le fichier téléchargé était nommé `archive.zip`.

Aucun numéro de version explicite du dataset n'a été identifié lors du téléchargement. La valeur « Usability 10.00 » affichée sur la page Kaggle correspond à un indicateur de la plateforme et non à un numéro de version du dataset.

Le corpus original est conservé en dehors du dépôt GitHub afin d'éviter d'y inclure des fichiers volumineux.

### 2.3 Vérification des images

Les images ont été vérifiées avant la préparation des partitions.

La vérification avec PIL (`Image.verify()`) n'a détecté aucune image corrompue parmi les 26 179 fichiers examinés.

Les dimensions des images d'origine sont variables. Elles ont donc été uniformisées pendant le prétraitement afin de permettre leur utilisation dans les architectures étudiées.

---

## 3. Préparation des données

### 3.1 Séparation des données

Le dataset a été divisé en trois sous-ensembles :

- 70 % pour l'entraînement ;
- 15 % pour la validation ;
- 15 % pour le test.

La séparation a été effectuée de manière stratifiée afin de conserver les proportions des dix classes dans les trois partitions.

La graine aléatoire utilisée est :

`SEED = 42`

La répartition obtenue est la suivante :

| Partition | Nombre d'images |
|---|---:|
| Entraînement | 18 325 |
| Validation | 3 927 |
| Test | 3 927 |
| **Total** | **26 179** |

Les fichiers suivants permettent de conserver la trace de cette préparation :

- `artifacts/split.csv` : correspondance entre chaque image et sa partition ;
- `artifacts/class_to_idx.json` : correspondance entre les classes et leurs indices.

Des vérifications ont également été effectuées pour confirmer l'absence de chevauchement entre les partitions et vérifier que leur union couvre l'ensemble du dataset.

### 3.2 Prétraitement et augmentation des images

Toutes les images sont redimensionnées et préparées pour être utilisées avec une résolution de **224 × 224 pixels**.

Les transformations appliquées aux données d'entraînement sont :

- `RandomResizedCrop(224, scale=(0.8, 1.0))` ;
- `RandomHorizontalFlip` ;
- `ColorJitter` avec une variation de luminosité, de contraste et de saturation de 0,15 ;
- `ToTensor()` ;
- `Normalize()`.

L'augmentation des données permet de diversifier les exemples présentés au modèle pendant l'entraînement et de limiter le risque de surapprentissage.

La transformation `ColorJitter` introduit de légères variations de luminosité, de contraste et de saturation. Elle permet ainsi de rendre le modèle moins dépendant des conditions visuelles exactes des images d'entraînement.

Pour la validation et le test, aucune augmentation aléatoire n'est appliquée. Les transformations sont déterministes :

- `Resize(256)` ;
- `CenterCrop(224)` ;
- `ToTensor()` ;
- `Normalize()`.

Cette différence garantit que les images de validation et de test sont évaluées dans des conditions reproductibles.

Les mêmes partitions et les mêmes dimensions d'entrée sont utilisées pour les deux familles de modèles.

---

## 4. Environnement technique

Les expériences ont été réalisées dans Google Colab avec un GPU NVIDIA Tesla T4.

### 4.1 Configuration matérielle et logicielle

| Élément | Version ou configuration |
|---|---|
| Environnement | Google Colab |
| Python | 3.13.18 |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| NumPy | 2.4.6 |
| Matplotlib | 3.10.0 |
| Pillow | 13.0.0 |
| Scikit-learn | 1.6.1 |
| GPU | NVIDIA Tesla T4 |
| Accélération | CUDA |
| Périphérique PyTorch | `cuda` |

PyTorch et Torchvision ont été utilisés avec leurs versions compatibles CUDA.

La disponibilité du GPU a été vérifiée avec `torch.cuda.is_available()`, qui a retourné `True`.

Le périphérique utilisé pour les expériences était donc :

`cuda`

### 4.2 Dépendances

Les dépendances Python complémentaires sont regroupées dans le fichier `requirements.txt`.

PyTorch et Torchvision doivent être installés séparément avec les versions et la configuration CUDA adaptées à l'environnement utilisé.

La procédure officielle d'installation est disponible ici :

https://pytorch.org/get-started/locally/

---

## 5. Architectures étudiées

### 5.1 CNN entraîné à partir de zéro

Le premier modèle est un réseau convolutif construit entièrement pour ce projet.

Il est initialisé avec des poids aléatoires et ne bénéficie d'aucun pré-entraînement.

Son architecture comprend :

- quatre blocs convolutifs ;
- des couches Batch Normalization ;
- des fonctions d'activation ReLU ;
- des opérations de Max Pooling ;
- une couche Adaptive Average Pooling ;
- des couches entièrement connectées ;
- des couches Dropout ;
- une couche de sortie correspondant aux dix classes.

La tête de classification comprend notamment deux couches linéaires, avec des couches Dropout pour limiter le surapprentissage.

Le Dropout est utilisé avec des probabilités de 0,4 et 0,3 dans la tête de classification.

Le modèle compte **423 082 paramètres entraînables**.

Cette architecture permet d'étudier les performances d'un CNN qui doit apprendre les caractéristiques visuelles directement à partir des images du dataset.

### 5.2 ResNet18 avec transfert d'apprentissage

Le deuxième modèle repose sur ResNet18, une architecture résiduelle pré-entraînée sur ImageNet.

Les poids utilisés sont :

`ResNet18_Weights.IMAGENET1K_V1`

La couche de classification originale est remplacée par une nouvelle tête adaptée aux dix classes d'Animals-10.

Cette tête comprend :

- une couche Dropout de probabilité 0,3 ;
- une couche linéaire de sortie vers les dix classes.

Dans cette expérience, l'ensemble du réseau est dégelé : **tous les paramètres de ResNet18 sont entraînables**.

Le modèle compte **11 181 642 paramètres entraînables**.

Le choix du fine-tuning complet permet d'adapter les représentations apprises sur ImageNet aux caractéristiques spécifiques du dataset Animals-10.

Les couches Batch Normalization suivent le comportement normal du modèle : leurs statistiques sont mises à jour pendant l'entraînement et utilisées en mode évaluation pendant la validation et le test.

---

## 6. Protocole expérimental

### 6.1 Les quatre expériences

Quatre expériences indépendantes ont été réalisées :

| Expérience | Architecture | Optimiseur |
|---|---|---|
| CNN_SGD | CNN entraîné de zéro | SGD |
| CNN_Adam | CNN entraîné de zéro | Adam |
| ResNet18_SGD | ResNet18 pré-entraîné | SGD |
| ResNet18_Adam | ResNet18 pré-entraîné | Adam |

Pour chaque expérience, un nouveau modèle et un nouvel optimiseur sont créés.

Les quatre expériences utilisent les mêmes partitions d'entraînement, de validation et de test.

### 6.2 Hyperparamètres

Les taux d'apprentissage initiaux sont les suivants :

| Expérience | Learning rate initial |
|---|---:|
| CNN_SGD | 0.0100 |
| CNN_Adam | 0.0010 |
| ResNet18_SGD | 0.0010 |
| ResNet18_Adam | 0.0001 |

Pour SGD, le momentum est fixé à 0,9.

Le weight decay est fixé à `1e-4`.

La taille de batch est de 32 images et la taille maximale d'entraînement est de 15 époques.

### 6.3 Scheduler et arrêt anticipé

Un scheduler `ReduceLROnPlateau` est utilisé pour adapter le taux d'apprentissage en fonction du F1-score macro de validation.

Ses principaux paramètres sont :

- mode : `max` ;
- facteur de réduction : 0,5 ;
- patience : 1 ;
- taux d'apprentissage minimal : `1e-6`.

Le scheduler réduit le taux d'apprentissage lorsque le F1-score macro de validation ne s'améliore plus suffisamment.

Un mécanisme d'arrêt anticipé permet également de mettre fin à l'entraînement lorsque les performances de validation cessent de progresser.

### 6.4 Calcul des métriques

Les métriques suivantes sont calculées à chaque époque :

- perte moyenne (*loss*) ;
- accuracy ;
- précision macro ;
- rappel macro ;
- F1-score macro.

Les métriques de classification sont calculées à partir de l'ensemble des prédictions de l'époque, et non à partir de la moyenne des scores calculés batch par batch.

La perte moyenne est pondérée par le nombre d'exemples de chaque batch.

Pendant l'entraînement, le modèle est placé en mode `model.train()`.

Pendant la validation, il est placé en mode `model.eval()` et les prédictions sont calculées avec `torch.no_grad()`.

Les métriques d'entraînement sont calculées sur les images transformées avec les augmentations aléatoires. Les métriques de validation sont calculées sur les images prétraitées de manière déterministe.

### 6.5 Sélection des meilleurs modèles

Pour chaque expérience, le meilleur checkpoint est sauvegardé selon le F1-score macro obtenu sur la validation.

Le checkpoint conserve notamment :

- les poids du modèle ;
- la famille et l'architecture du modèle ;
- l'époque du meilleur résultat ;
- le F1-score macro de validation ;
- la correspondance `class_to_idx` ;
- la taille d'image ;
- les paramètres de normalisation ;
- la graine aléatoire ;
- l'optimiseur et ses paramètres ;
- les informations relatives au scheduler.

Les modèles finaux sont sélectionnés uniquement à partir des performances de validation.

Le jeu de test n'est pas utilisé pour choisir les hyperparamètres, les époques ou les modèles.

---

## 7. Résultats des quatre expériences

### 7.1 Comparaison des expériences sur la validation

Le tableau suivant présente les résultats obtenus pendant les quatre expériences.

| Expérience | Paramètres entraînables | Meilleure époque | F1 macro validation | Durée |
|---|---:|---:|---:|---:|
| CNN_SGD | 423 082 | 9 | 0,5370 | 27 min 51 s |
| CNN_Adam | 423 082 | 10 | 0,6349 | 29 min 12 s |
| ResNet18_SGD | 11 181 642 | 4 | 0,9685 | 21 min 11 s |
| ResNet18_Adam | 11 181 642 | 9 | 0,9655 | 30 min 13 s |

Les durées correspondent aux durées enregistrées pendant les expériences dans l'environnement utilisé.

### 7.2 Analyse des résultats

Les résultats montrent une différence importante entre le CNN entraîné de zéro et ResNet18.

Pour le CNN, Adam obtient un meilleur F1-score macro de validation que SGD :

- CNN + SGD : 53,70 % ;
- CNN + Adam : 63,49 %.

Adam apporte donc une amélioration d'environ 9,79 points de pourcentage par rapport à SGD pour cette architecture.

Pour ResNet18, les deux optimiseurs obtiennent des performances élevées :

- ResNet18 + SGD : 96,85 % ;
- ResNet18 + Adam : 96,55 %.

SGD obtient ici le meilleur F1-score macro de validation, avec une différence d'environ 0,30 point de pourcentage.

Le modèle ResNet18 converge également vers de très bonnes performances en moins d'époques que le CNN construit de zéro.

### 7.3 Sélection des modèles

Pour la comparaison finale sur le jeu de test, les deux configurations retenues sont :

- **CNN + Adam**, avec un F1-score macro de validation de 0,6349 ;
- **ResNet18 + SGD**, avec un F1-score macro de validation de 0,9685.

Ce choix est effectué uniquement à partir des performances de validation.

### 7.4 Historiques et courbes d'apprentissage

Les historiques CSV et les graphiques permettent d'étudier l'évolution des performances au fil des époques.

Les fichiers d'historique enregistrent notamment la loss, l'accuracy, la précision macro, le rappel macro et le F1-score macro pour l'entraînement et la validation.

Les graphiques permettent d'observer :

- la vitesse de convergence de chaque modèle ;
- l'évolution de la perte d'entraînement et de validation ;
- la progression du F1-score macro ;
- les écarts entre les performances d'entraînement et de validation ;
- les éventuels signes de surapprentissage.

Les quatre graphiques sont disponibles dans le dossier `results/` :

- `CNN_SGD_curves.png`
- `CNN_Adam_curves.png`
- `ResNet18_SGD_curves.png`
- `ResNet18_Adam_curves.png`

Les historiques correspondants sont également conservés dans ce dossier au format CSV.

---

## 8. Évaluation finale sur le jeu de test

Après la sélection des configurations, les meilleurs checkpoints sont rechargés et évalués sur les mêmes images du jeu de test.

### 8.1 Résultats globaux

| Métrique | CNN + Adam | ResNet18 + SGD |
|---|---:|---:|
| Loss | 0,9738 | 0,1106 |
| Accuracy | 67,20 % | 97,02 % |
| Précision macro | 67,60 % | 96,79 % |
| Rappel macro | 62,80 % | 96,54 % |
| F1-score macro | 64,25 % | 96,64 % |

### 8.2 Interprétation

Sur le jeu de test, ResNet18 obtient une accuracy de 97,02 % et un F1-score macro de 96,64 %.

Le CNN entraîné de zéro obtient une accuracy de 67,20 % et un F1-score macro de 64,25 %.

L'écart de F1-score macro entre les deux modèles est donc d'environ **32,40 points de pourcentage**.

Cette différence montre l'intérêt du transfert d'apprentissage dans cette expérience.

ResNet18 bénéficie de représentations visuelles déjà apprises sur ImageNet. Le modèle dispose ainsi d'une base de caractéristiques plus riche dès le début de l'entraînement.

Le CNN, quant à lui, doit apprendre progressivement les caractéristiques utiles à partir du seul dataset Animals-10. Malgré l'utilisation de Batch Normalization, de Dropout et d'augmentations, ses performances restent nettement inférieures.

### 8.3 Comparaison validation-test

| Modèle sélectionné | F1 macro validation | F1 macro test |
|---|---:|---:|
| CNN + Adam | 63,49 % | 64,25 % |
| ResNet18 + SGD | 96,85 % | 96,64 % |

Pour le CNN, le F1-score macro du test est légèrement supérieur à celui de la validation.

Pour ResNet18, le score de test est légèrement inférieur au score de validation.

Ces différences restent faibles au regard des performances globales observées. Elles ne permettent toutefois pas, à elles seules, de conclure définitivement sur la capacité de généralisation des modèles.

### 8.4 Performances par classe et matrices de confusion

Le notebook produit les rapports de classification par classe et les matrices de confusion pour les deux modèles sélectionnés.

Ces éléments permettent d'examiner plus précisément les classes bien reconnues et celles qui provoquent davantage d'erreurs.

Le F1-score macro est particulièrement utile ici, car il accorde le même poids à chacune des dix classes, indépendamment du nombre d'images qu'elle contient.

Les matrices de confusion sont enregistrées dans le dossier `results/` :

- `CNN_confusion_matrix.png`
- `ResNet18_confusion_matrix.png`

Elles permettent de visualiser les prédictions correctes et les confusions entre les différentes catégories.

---

## 9. Analyse qualitative des erreurs

Une analyse qualitative des erreurs a été réalisée à partir de cinq prédictions incorrectes pour chacun des deux modèles sélectionnés.

Le dossier `results/` contient les visualisations suivantes :

- `CNN_five_errors_to_review.png`
- `ResNet18_five_errors_to_review.png`

Le fichier `error_analysis_to_complete.csv` regroupe dix observations au total :

- cinq erreurs du CNN ;
- cinq erreurs de ResNet18.

Pour chaque erreur, le fichier contient :

- le modèle concerné ;
- le chemin relatif de l'image ;
- la classe réelle ;
- la classe prédite ;
- une observation visuelle ;
- une explication possible à vérifier ;
- une piste d'amélioration.

Cette analyse permet de compléter les résultats numériques par une interprétation qualitative.

Les erreurs peuvent notamment être étudiées sous l'angle de la ressemblance visuelle entre certaines catégories, de la qualité des images, de l'angle de prise de vue, de l'arrière-plan ou de la visibilité de l'animal.

Les explications proposées constituent des hypothèses à vérifier à partir des images concernées. Elles ne doivent pas être considérées automatiquement comme des causes démontrées des erreurs.

---

## 10. Analyse générale et discussion

### 10.1 Convergence et performances

Les expériences montrent que ResNet18 atteint des performances nettement supérieures à celles du CNN entraîné de zéro.

Le meilleur modèle de la famille ResNet18, entraîné avec SGD, atteint un F1-score macro de validation de 96,85 % dès sa quatrième époque.

Le meilleur CNN, entraîné avec Adam, atteint un F1-score macro de validation de 63,49 % à sa dixième époque.

Cette différence peut s'expliquer par le pré-entraînement de ResNet18 sur ImageNet. Les premières couches du réseau ont déjà appris des caractéristiques visuelles générales qui peuvent être réutilisées pour reconnaître les animaux.

Le CNN construit de zéro doit apprendre ces caractéristiques sans bénéficier de cette initialisation.

### 10.2 Influence de l'optimiseur

L'influence de l'optimiseur varie selon l'architecture.

Pour le CNN, Adam obtient de meilleurs résultats que SGD. Il semble donc mieux adapté à l'apprentissage de cette architecture dans les conditions expérimentales retenues.

Pour ResNet18, SGD obtient un résultat légèrement supérieur à Adam sur la validation et sur le test dans les configurations sélectionnées.

Il ne s'agit cependant pas d'une preuve générale de supériorité de SGD ou d'Adam. Les taux d'apprentissage initiaux diffèrent selon les expériences et les architectures, et les résultats dépendent également du scheduler et des autres hyperparamètres.

### 10.3 Coût d'entraînement

ResNet18 contient environ 11,18 millions de paramètres entraînables, contre environ 423 000 pour le CNN.

Malgré ce nombre de paramètres beaucoup plus important, ResNet18 + SGD a obtenu la meilleure performance en environ 21 minutes et 11 secondes, contre environ 29 minutes et 12 secondes pour CNN + Adam.

Dans cet environnement, le transfert d'apprentissage permet donc d'obtenir de meilleures performances tout en réduisant le temps nécessaire pour atteindre le meilleur résultat de validation.

Les durées restent toutefois dépendantes du matériel, de la disponibilité du GPU et des conditions d'exécution de Google Colab.

### 10.4 Limites de l'expérience

Plusieurs limites doivent être prises en compte :

- Les expériences ont été réalisées avec une seule graine principale, fixée à 42.
- Les résultats peuvent varier avec d'autres partitions ou initialisations.
- Les taux d'apprentissage ont été choisis pour les configurations étudiées et ne représentent pas une recherche exhaustive d'hyperparamètres.
- Les durées mesurées dépendent du matériel et de l'environnement Google Colab.
- L'analyse qualitative porte sur un nombre limité d'erreurs.
- ResNet18 est entièrement fine-tuné, ce qui implique un coût d'entraînement différent d'une stratégie où seules les dernières couches seraient entraînées.

Par ailleurs, même si les graines aléatoires sont réinitialisées au début de chaque expérience, le générateur utilisé par le DataLoader pour l'ordre des mini-batchs évolue au fil des expériences. Les partitions restent identiques, mais l'ordre des mini-batchs n'est donc pas nécessairement réinitialisé de manière indépendante pour chaque expérience.

Cette particularité constitue une limite de reproductibilité à prendre en compte dans l'interprétation des résultats.

### 10.5 Améliorations possibles

Plusieurs pistes pourraient être explorées pour améliorer le travail :

- Répéter les expériences avec plusieurs graines aléatoires.
- Effectuer une recherche plus approfondie des taux d'apprentissage.
- Comparer le fine-tuning complet de ResNet18 avec une stratégie où certaines couches sont gelées.
- Tester d'autres architectures pré-entraînées.
- Étudier plus précisément les classes présentant les erreurs les plus fréquentes.
- Comparer différentes stratégies d'augmentation des données.
- Réinitialiser explicitement le générateur du DataLoader pour chaque expérience afin de mieux contrôler l'ordre des mini-batchs.

---

## 11. Structure du projet et organisation des fichiers

Le projet est organisé de manière à séparer le notebook principal, les artefacts nécessaires à la reproductibilité, les checkpoints des modèles et les résultats des expériences.

L'organisation du projet est la suivante :

```text
Livrables/
│
├── CNN_Animals10_Comparaison_Transfert_Apprentissage.ipynb
├── README.md
├── requirements.txt
├── .gitignore
│
├── artifacts/
│   ├── class_to_idx.json
│   └── split.csv
│
├── checkpoints/       # dossier local, exclu de Git
│   ├── CNN_SGD_best.pth
│   ├── CNN_Adam_best.pth
│   ├── ResNet18_SGD_best.pth
│   └── ResNet18_Adam_best.pth
│
└── results/
    ├── CNN_Adam_curves.png
    ├── CNN_Adam_history.csv
    ├── CNN_SGD_curves.png
    ├── CNN_SGD_history.csv
    ├── CNN_confusion_matrix.png
    ├── CNN_five_errors_to_review.png
    │
    ├── ResNet18_Adam_curves.png
    ├── ResNet18_Adam_history.csv
    ├── ResNet18_SGD_curves.png
    ├── ResNet18_SGD_history.csv
    ├── ResNet18_confusion_matrix.png
    ├── ResNet18_five_errors_to_review.png
    │
    ├── error_analysis_to_complete.csv
    ├── experiments_summary.csv
    └── test_summary.csv
```

**Remarque :** les noms des fichiers de checkpoints illustrent ceux prévus par le notebook. Le dossier `checkpoints/` est conservé localement et exclu du dépôt GitHub. Les fichiers de résultats listés correspondent à ceux visibles dans le dossier `Livrables` de notre drive personnel.

### 11.1. Dossier `artifacts/`

Ce dossier contient les fichiers nécessaires pour conserver la préparation des données et assurer la cohérence des expériences.

- **`class_to_idx.json`** : enregistre la correspondance entre les noms des classes et leurs indices numériques.
- **`split.csv`** : conserve la répartition des images entre les ensembles d'entraînement, de validation et de test.

Ces fichiers permettent de retrouver les mêmes partitions lors d'une nouvelle exécution du projet.

### 11.2. Dossier `checkpoints/`

Ce dossier contient les meilleurs checkpoints sauvegardés pendant les quatre expériences.

Chaque checkpoint correspond au meilleur modèle obtenu selon le F1-score macro sur l'ensemble de validation.

Les checkpoints permettent de recharger les modèles sélectionnés sans devoir reprendre leur entraînement.

Les fichiers `.pth` sont conservés localement et ne doivent pas être envoyés sur GitHub en raison de leur taille. Ils peuvent être régénérés en exécutant les expériences dans le notebook.

### 11.3. Dossier `results/`

Ce dossier regroupe les résultats produits pendant les expériences.

**Historiques d'entraînement (`*_history.csv`)**

Les quatre fichiers CSV conservent l'évolution des métriques à chaque époque pour les différentes configurations :

- `CNN_SGD_history.csv`
- `CNN_Adam_history.csv`
- `ResNet18_SGD_history.csv`
- `ResNet18_Adam_history.csv`

Ils permettent d'étudier la convergence et l'évolution des performances sur les ensembles d'entraînement et de validation.

**Courbes d'entraînement (`*_curves.png`)**

Les quatre images présentent les courbes d'évolution des expériences :

- `CNN_SGD_curves.png`
- `CNN_Adam_curves.png`
- `ResNet18_SGD_curves.png`
- `ResNet18_Adam_curves.png`

Elles facilitent la comparaison de la convergence, de la stabilité de l'apprentissage et des éventuels écarts entre entraînement et validation.

**Matrices de confusion**

- `CNN_confusion_matrix.png`
- `ResNet18_confusion_matrix.png`

Ces figures permettent d'identifier les confusions entre les dix classes et de comparer les comportements des deux modèles sélectionnés.

**Analyse visuelle des erreurs**

- `CNN_five_errors_to_review.png`
- `ResNet18_five_errors_to_review.png`
- `error_analysis_to_complete.csv`

Ces fichiers regroupent les erreurs de classification examinées pour les deux modèles, ainsi que les observations visuelles, les explications possibles et les pistes d'amélioration.

**Tableaux récapitulatifs**

- `experiments_summary.csv` : synthèse des quatre expériences, avec notamment les hyperparamètres, le nombre de paramètres entraînables, la meilleure époque, le meilleur F1-score de validation et la durée d'entraînement.
- `test_summary.csv` : synthèse de l'évaluation finale des deux modèles sélectionnés sur le jeu de test.

### 11.4. Fichiers principaux à la racine

- **`CNN_Animals10_Comparaison_Transfert_Apprentissage.ipynb`** : notebook contenant le code, les expériences, les évaluations et les visualisations.
- **`README.md`** : documentation du projet, du protocole expérimental, des résultats et des limites.
- **`requirements.txt`** : dépendances Python complémentaires. PyTorch et Torchvision sont installés séparément avec la configuration CUDA adaptée.
- **`.gitignore`** : règles permettant d'exclure les données volumineuses, les checkpoints et les fichiers temporaires.

Le dataset original n'est pas intégré au dépôt GitHub. Il doit être téléchargé séparément depuis Kaggle.

### 11.5. Fichier `.gitignore`

Le fichier `.gitignore` permet d'éviter l'envoi de données volumineuses, de checkpoints et de fichiers temporaires.

```gitignore
data/
*.zip
*.pt
*.pth
checkpoints/
runs/
wandb/
.ipynb_checkpoints/
.env
kaggle.json
__pycache__/
```

---

## 12. Instructions pour reproduire les expériences

### 12.1 Préparer l'environnement

Créer un environnement Python compatible avec les versions utilisées pendant les expériences.

Installer d'abord PyTorch et Torchvision avec une configuration CUDA adaptée au matériel, à partir du site officiel :

https://pytorch.org/get-started/locally/

Installer ensuite les autres dépendances :

```bash
pip install -r requirements.txt
```

### 12.2 Préparer le dataset

Télécharger Animals-10 depuis Kaggle et organiser les images selon les dossiers de classes attendus par le notebook.

Le chemin du dataset doit être adapté à l'environnement d'exécution.

Dans le notebook utilisé pour les expériences, les chemins de travail sont notamment :

```text
/content/drive/MyDrive/Animals10
/content/animals10_data
```

Le corpus n'est pas fourni dans le dépôt GitHub.

### 12.3 Exécuter le notebook

Ouvrir le notebook :

`CNN_Animals10_Comparaison_Transfert_Apprentissage.ipynb`

Les cellules doivent être exécutées dans l'ordre.

Le notebook prend en charge :

1. l'importation des bibliothèques ;
2. la configuration de l'environnement ;
3. la préparation et la vérification du dataset ;
4. la création ou le chargement des partitions ;
5. la préparation des DataLoaders ;
6. la définition des architectures ;
7. l'entraînement des quatre configurations ;
8. la sauvegarde des historiques et des checkpoints ;
9. la comparaison des expériences ;
10. la sélection des modèles ;
11. l'évaluation sur le jeu de test ;
12. la production des rapports et matrices de confusion ;
13. l'analyse qualitative des erreurs.

Les checkpoints doivent être régénérés localement en exécutant les expériences. Ils ne sont pas versionnés dans le dépôt.

### 12.4 Reproduire l'évaluation finale

Les deux configurations retenues sont :

- CNN + Adam ;
- ResNet18 + SGD.

L'évaluation doit utiliser les checkpoints correspondant aux meilleurs scores de validation et le même jeu de test pour les deux modèles.

Le jeu de test ne doit pas être utilisé pour sélectionner les modèles ou ajuster les hyperparamètres.

---

## 13. Conclusion

Ce projet a permis de comparer deux approches de classification d'images sur Animals-10 : un CNN entraîné entièrement à partir de zéro et un modèle ResNet18 pré-entraîné sur ImageNet.

Les résultats obtenus montrent un avantage important du transfert d'apprentissage dans les conditions expérimentales retenues.

Le meilleur CNN, entraîné avec Adam, atteint un F1-score macro de 64,25 % sur le jeu de test, tandis que ResNet18 entraîné avec SGD atteint 96,64 %.

ResNet18 obtient ainsi de meilleures performances sur l'ensemble des métriques globales étudiées, malgré un nombre de paramètres entraînables beaucoup plus élevé.

Les expériences montrent également que le choix de l'optimiseur dépend de l'architecture : Adam est plus performant que SGD pour le CNN étudié, tandis que SGD obtient un léger avantage pour ResNet18.

Enfin, cette comparaison met en évidence l'intérêt des modèles pré-entraînés lorsque le dataset disponible est limité par rapport aux grands corpus utilisés pour le pré-entraînement.

Les résultats restent à interpréter en tenant compte des limites de l'étude, notamment l'utilisation d'une seule graine principale, le choix des hyperparamètres et les conditions matérielles de l'entraînement.

**En conclusion, dans le cadre de cette expérimentation sur Animals-10, le transfert d'apprentissage avec ResNet18 constitue l'approche la plus performante, aussi bien en qualité de classification qu'en temps nécessaire pour atteindre le meilleur résultat de validation.**
