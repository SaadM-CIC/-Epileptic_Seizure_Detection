# %% [markdown]
# # 05 — Caractéristiques : pouvoir discriminant, redondance, PCA
#
# Les caractéristiques sont calculées par `scripts/build_features.py` (fonctions de `src/feature_extraction.py`)
# sur toutes les fenêtres de 2 s, pour 18 canaux :
#
# | Famille | Variables par canal |
# |---|---|
# | time (A) | mean, var, rms, kurtosis, skewness, zcr, line length |
# | freq (B, Welch) | log puissance totale, log puissance et puissance relative des 5 bandes, fréquence dominante, entropie spectrale, SEF90 |
# | fft (B, périodogramme) | mêmes descripteurs estimés par périodogramme (pour la comparaison E1a) |
# | stft | moyenne et écart-type temporels de la log-puissance de chaque bande (sous-fenêtres de 0,5 s) |
# | dwt (C) | log-énergie, énergie relative et écart-type de A5, D5…D1, entropie en ondelettes |
# | nonlin (D) | approximate entropy, sample entropy (m = 2, r = 0,2σ) |
# | hjorth (E) | activity, mobility, complexity |
#
# **Questions.** Quelles familles séparent le mieux les classes ? Quelle part des variables est redondante ?
# Les classes sont-elles séparables dans un espace de faible dimension (PCA) ?

# %%
import sys
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src import config
from src.classification import load_features, feature_columns, training_set
from src.feature_selection import correlation_table, fisher_score, CorrelationFilter

sns.set_theme(style="whitegrid")
FIG = config.FIGURES_DIR
HYBRID = ["time", "freq", "stft", "dwt", "nonlin", "hjorth"]

df = load_features()
cols = feature_columns(df, HYBRID)
print(df.shape, "|", len(cols), "variables hybrides |", df.patient.nunique(), "patients")
# Jeu équilibré pour l'analyse descriptive (mêmes règles que l'entraînement : tampon de 30 min)
tr = training_set(df, ratio=3.0)
print(tr.label.value_counts().to_dict())

# %% [markdown]
# ## 1. Quelles familles et quelles variables séparent le mieux ? (AUC univariée par patient)
#
# Pour chaque variable de type « caractéristique » (moyenne des 18 canaux), on calcule l'AUC par patient
# puis on la résume par |AUC − 0,5| moyen et par la **cohérence de signe** (part des patients où l'AUC est du
# même côté de 0,5 que la médiane).

# %%
base = sorted(set("__".join(c.split("__")[:2]) for c in cols))
rows = []
for p, g in tr.groupby("patient"):
    if g.label.sum() < 10: continue
    for b in base:
        v = g[[c for c in cols if c.startswith(b + "__")]].mean(axis=1)
        rows.append({"patient": p, "variable": b, "famille": b.split("__")[0], "AUC": roc_auc_score(g.label, v)})
A = pd.DataFrame(rows)
summ = A.groupby(["famille", "variable"]).AUC.agg(["median", "min", "max"])
summ["sep"] = (A.assign(s=(A.AUC - 0.5).abs()).groupby(["famille", "variable"]).s.mean())
summ["coherence"] = A.groupby(["famille", "variable"]).apply(
    lambda g: np.mean(np.sign(g.AUC - 0.5) == np.sign(g.AUC.median() - 0.5)))
top = summ.sort_values("sep", ascending=False).head(20)
fig, ax = plt.subplots(figsize=(10, 7))
order = top.index.get_level_values(1)
sns.boxplot(A[A.variable.isin(order)], y="variable", x="AUC", hue="famille", order=order, dodge=False, ax=ax, fliersize=2)
ax.axvline(0.5, c="k", ls="--"); ax.set_title("20 variables les plus discriminantes : AUC par patient")
plt.tight_layout(); plt.savefig(FIG / "05_feature_auc.png", dpi=150); plt.show()
top.round(3)

# %%
fam = A.assign(s=(A.AUC - 0.5).abs()).groupby(["famille", "patient"]).s.max().unstack(0)
fig, ax = plt.subplots(figsize=(9, 4))
sns.boxplot(fam, ax=ax); ax.set(ylabel="max |AUC − 0,5| dans la famille", title="Meilleure variable de chaque famille, par patient")
plt.tight_layout(); plt.savefig(FIG / "05_family_separability.png", dpi=150); plt.show()
fam.describe().loc[["mean", "min"]].round(3)

# %% [markdown]
# ## 2. Redondance : quelle part des variables apporte une information nouvelle ?

# %%
X = StandardScaler().fit_transform(tr[cols].fillna(tr[cols].median()))
for th in [0.99, 0.95, 0.9, 0.8]:
    kept = CorrelationFilter(th).fit(X).support_.sum()
    print(f"|rho| > {th} : {kept} variables gardées sur {len(cols)}")
one = [c for c in cols if c.endswith("__C3-P3")]
C = tr[one].corr()
C.index = C.columns = [c.split("__", 1)[1].replace("__C3-P3", "") for c in one]
fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(C, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, xticklabels=True, yticklabels=True)
ax.tick_params(labelsize=6); ax.set_title("Corrélations entre variables (canal C3-P3)")
plt.tight_layout(); plt.savefig(FIG / "05_correlation_matrix.png", dpi=150); plt.show()
correlation_table(tr[one], 0.95).head(15)

# %% [markdown]
# **Lecture (résultats obtenus).** Les variables les plus discriminantes sont des mesures d'énergie dans les
# bandes theta et alpha (DWT D5 et D4, Welch, STFT) et la puissance totale : AUC médiane de 0,90 à 0,94 entre
# patients. Mais leur AUC minimale descend à 0,07–0,25 : chez au moins un patient, la crise **baisse** l'énergie
# dans ces bandes. Seules quelques variables (line length, énergie beta, D3) gardent le même sens chez tous les
# patients. Les entropies non linéaires sont les moins séparatrices. Ce constat explique l'écart entre modèles
# spécifiques au patient et inter-patients (notebook 06).
#
# **Lecture.** Les redondances attendues apparaissent : var, rms et Hjorth activity mesurent la même énergie ;
# log-puissance de bande Welch et log-énergie DWT de la sous-bande correspondante sont fortement corrélées ;
# ApEn et SampEn aussi. Le filtre de corrélation (|ρ| > 0,95) est donc intégré au Pipeline, ajusté sur le train.

# %% [markdown]
# ## 3. PCA : les classes sont-elles séparables en faible dimension ?

# %%
pca = PCA(200, random_state=0).fit(X)
Z = pca.transform(X)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].plot(np.cumsum(pca.explained_variance_ratio_), marker="o", ms=3)
ax[0].set(xlabel="nombre de composantes", ylabel="variance expliquée cumulée", title="PCA sur les variables hybrides")
ax[0].axhline(0.9, ls="--", c="gray")
idx = np.random.default_rng(0).permutation(len(Z))[:8000]
sns.scatterplot(x=Z[idx, 0], y=Z[idx, 1], hue=tr.label.values[idx], s=5, alpha=0.4, ax=ax[1], palette={0: "C0", 1: "C3"})
ax[1].set(xlabel="CP1", ylabel="CP2", title="Projection sur les 2 premières composantes (tous patients)")
plt.tight_layout(); plt.savefig(FIG / "05_pca.png", dpi=150); plt.show()
print("composantes pour 90 % de variance :", int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9) + 1))

# %% [markdown]
# **Lecture.** La PCA est non supervisée : ses premières composantes suivent la variance (souvent l'énergie
# globale et les artefacts), pas forcément la séparation des classes. Le recouvrement visible dans le plan
# CP1–CP2, tous patients confondus, illustre la variabilité inter-patients. L'effet de la PCA sur la classification
# est mesuré dans l'expérience S_pca (notebook 06).
#
# ## Critères de validation
# - pouvoir discriminant mesuré par patient, et non sur les fenêtres poolées ;
# - redondance quantifiée et traitée dans le Pipeline (pas sur l'ensemble des données).
