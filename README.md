# Automated Epileptic Seizure Detection Using Digital Signal Processing and Classical Machine Learning

Détection automatique de crises épileptiques sur le dataset **CHB-MIT Scalp EEG** (PhysioNet), par traitement
du signal (Fourier, Welch, STFT, ondelettes, entropies, Hjorth) et Machine Learning classique
(régression logistique, SVM, Random Forest, XGBoost, KNN). **Aucun réseau de neurones.**

## Arborescence

```
Epileptic_Seizure_Detection/
├── data/
│   ├── raw/          # EDF CHB-MIT + chbXX-summary.txt, RECORDS, SUBJECT-INFO
│   ├── processed/    # (réservé) signaux prétraités
│   └── features/     # caractéristiques par enregistrement (parquet)
├── notebooks/        # 01 à 07 : analyse, figures et interprétation
│   └── src_py/       # sources des notebooks (format « # %% »), converties par scripts/build_notebooks.py
├── src/
│   ├── config.py             # toutes les constantes (canaux, filtres, fenêtres, bandes, graine)
│   ├── data_loader.py        # summary -> étiquettes, téléchargement, lecture EDF (MNE)
│   ├── preprocessing.py      # Butterworth / Chebyshev, notch 60 Hz, fenêtrage, étiquetage
│   ├── spectral_analysis.py  # FFT, périodogramme, Welch, STFT, puissances de bande, entropie spectrale
│   ├── wavelet_analysis.py   # DWT, paquets d'ondelettes, CWT
│   ├── feature_extraction.py # familles time, freq, fft, stft, dwt, nonlin (ApEn, SampEn), hjorth
│   ├── feature_selection.py  # filtre de corrélation, ANOVA, information mutuelle, arbres, PCA
│   ├── classification.py     # Pipelines sans fuite, schémas de validation A et B
│   └── evaluation.py         # métriques par fenêtre et par événement (FA/h, latence)
├── scripts/          # chaîne reproductible en ligne de commande
├── tests/            # tests unitaires des briques mathématiques
├── models/           # modèles entraînés (joblib) pour l'application
├── results/
│   ├── figures/
│   └── metrics/      # CSV par patient, résumés, prédictions
├── app/streamlit_app.py
├── requirements.txt
└── README.md
```

Ajouts à l'arborescence initiale : `src/config.py`, `src/__init__.py`, `scripts/`, `tests/` et `notebooks/src_py/`.

## Reproduire

```bash
pip install -r requirements.txt

# 1. Données : tous les EDF avec crise + 3 EDF sans crise par cas (213 fichiers, ~14 Go)
python -m scripts.download_data 3
#    (un seul patient, ~10 fichiers, ~400 Mo : python -m scripts.download_data 3 chb01)

# 2. Caractéristiques (environ 15 s par heure d'EEG et par cœur)
python -m scripts.build_features 4
#    (un seul patient : python -m scripts.build_features 4 chb01)
#    Étude de cas du rapport (figures et tableaux de chb01) : python -m scripts.report_chb01

# 3. Expériences : A = spécifique au patient, B = inter-patients
python -m scripts.run_experiments A
python -m scripts.run_experiments B

# 4. Modèles pour l'application (XGBoost hybride, un modèle sans chaque patient)
python -m scripts.train_final_models

# 5. Notebooks (conversion + exécution)
python -m scripts.build_notebooks --run

# 6. Application
streamlit run app/streamlit_app.py

# Tests
python -m pytest tests
```

## Application : onglet « Cerveau 3D »

`src/brain_viz.py` (Plotly) affiche un cerveau schématique en 3D avec les 19 électrodes 10-20, colorié
fenêtre par fenêtre par un score d'activité par voie (énergie 1-12 Hz, score z robuste par rapport à
l'enregistrement). Lecture animée synchronisée avec le signal EEG, rotation et zoom à la souris, choix d'une
région (rôle, voies, score maximal, part de fenêtres anormales). Le modèle n'est pas anatomique et le score
est descriptif : il ne remplace pas le classifieur.

## Déploiement sur Streamlit Community Cloud

1. Crée une application depuis ce dépôt GitHub, sur la branche `main`.
2. Indique `app/streamlit_app.py` comme fichier d'entrée.
3. Streamlit installe les dépendances depuis `requirements.txt`.

Les enregistrements EEG bruts et les résultats d'expériences ne sont pas inclus dans le dépôt. Dans
l'application déployée, sélectionne **Importer un EDF** et charge un fichier compatible pour l'analyser.
Les modèles entraînés nécessaires à l'onglet de classification sont inclus dans `models/`.

## Choix méthodologiques

| Élément | Choix | Justification |
|---|---|---|
| Canaux | 18 bipolaires communs (double banane + FZ-CZ, CZ-PZ) | présents dans tous les montages compatibles ; T8-P8 dupliqué et P7-T7 (= −T7-P7) exclus |
| Filtrage | Butterworth ordre 4, 0,5–40 Hz, aller-retour + notch 60 Hz | pas d'ondulation dans la bande, phase nulle ; secteur américain vérifié à 60 Hz (notebook 01) |
| Fenêtres | 2 s (Δf = 0,5 Hz), flux sans recouvrement ; fenêtres ictales supplémentaires décalées de 1 s à l'entraînement | compromis temps-fréquence ; plus d'exemples de la classe minoritaire |
| Étiquettes | 1 = fenêtre entièrement dans la crise, 0 = hors crise, −1 = bord (exclu de l'entraînement) | bornes d'expert imprécises de quelques secondes |
| Classe 0 à l'entraînement | hors ±30 min autour des crises, sous-échantillonnée (×5 en A, ×3 en B), stratifiée par patient | éviter le pré/postictal, traiter le déséquilibre (~0,3 % d'ictal) |
| Validation A | leave-one-seizure-record-out par patient (≥ 3 enregistrements avec crise) | scénario de Shoeb et Guttag (2010) |
| Validation B | leave-one-patient-out, chb01 et chb21 regroupés | généralisation à un patient jamais vu |
| Anti-fuite | imputation, standardisation, filtre de corrélation, sélection, classifieur dans un `Pipeline` ; recherche d'hyperparamètres par `GroupKFold` interne | aucune statistique du test n'est utilisée |
| Événements | alarme si 3 fenêtres positives consécutives (6 s) ; fusion si écart < 30 s ; tolérance de 10 s avant le début | distinguer classification de fenêtres et détection de crises |

## Résultats principaux (exécutions réelles, 23 patients, 198 crises, ~296 h testées)

Moyennes sur les patients, seuil 0,5, alarme après 3 fenêtres positives consécutives. Détail : `results/metrics/summary_A.csv`, `summary_B.csv` et notebooks 06–07.

| Expérience | Schéma | ROC-AUC | Crises détectées | Fausses alarmes / 24 h | Latence médiane |
|---|---|---|---|---|---|
| Welch + SVM RBF | A (par patient) | 0,977 | 187 / 198 | 32 | 6,5 s |
| DWT + Random Forest | A | 0,975 | 191 / 198 | 17 | 8,0 s |
| Hybride + XGBoost (réglé) | A | 0,979 | 186 / 198 | 38 | 6,7 s |
| STFT + SVM RBF | B (inter-patients) | 0,862 | 112 / 198 | 115 | 16,1 s |
| Hybride + XGBoost (réglé) | B | 0,879 | 99 / 198 | 97 | 14,4 s |
| Hybride + Random Forest | B | 0,887 | 80 / 198 | 66 | 20,8 s |

Le modèle spécifique au patient détecte environ 95 % des crises ; un patient jamais vu en perd environ la moitié.
Le taux de fausses alarmes reste élevé par rapport à Shoeb et Guttag (2010, 2 par 24 h). Leur détecteur empile
3 fenêtres consécutives dans le vecteur d'entrée, alors qu'ici chaque fenêtre est classée seule.

## Limites

- Sous-ensemble de CHB-MIT (fichiers avec crise + 3 fichiers sans crise par cas) : le taux de fausses alarmes est
  mesuré sur ces heures, pas sur les ~980 h complètes.
- Population pédiatrique, un seul centre, sevrage médicamenteux : validité externe limitée.
- Filtrage aller-retour non causal (analyse hors ligne).
- Le seuil de décision est fixé à 0,5 ; l'effet du seuil est étudié dans le notebook 07.

## Licence des données

CHB-MIT Scalp EEG Database, Guttag (2010), PhysioNet, DOI 10.13026/C2K01R, licence Open Data Commons Attribution v1.0.
