# %% [markdown]
# # 06 — Classification : apport de chaque représentation et comparaison des modèles
#
# Les expériences sont exécutées par `scripts/run_experiments.py` (code de `src/classification.py`) ; ce notebook
# lit leurs résultats. Deux schémas de validation :
#
# - **A — spécifique au patient** : pour chaque patient avec au moins 3 enregistrements contenant une crise,
#   chaque enregistrement avec crise est testé une fois (leave-one-seizure-record-out) ; les enregistrements sans
#   crise sont répartis entre les plis. Modèle entraîné sur les autres enregistrements du même patient.
# - **B — inter-patients** : leave-one-patient-out (chb01 et chb21 regroupés, même sujet).
#
# Dans les deux cas : Pipeline (imputation → standardisation → filtre de corrélation → sélection → classifieur)
# ajusté sur le train du pli ; interictal sous-échantillonné (hors ±30 min autour des crises) et poids de classe
# équilibrés à l'entraînement uniquement ; test sur le flux continu au ratio naturel ; seuil 0,5.
# Les métriques sont calculées **par patient** puis moyennées.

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
from scipy.stats import wilcoxon

from src import config

sns.set_theme(style="whitegrid")
FIG, MET = config.FIGURES_DIR, config.METRICS_DIR
per = {s: pd.read_csv(MET / f"per_patient_{s}.csv") for s in "AB" if (MET / f"per_patient_{s}.csv").exists()}
summ = {s: pd.read_csv(MET / f"summary_{s}.csv", index_col=0) for s in per}
COLS = ["sensitivity", "specificity", "f1", "roc_auc", "pr_auc", "event_sensitivity", "fa_per_24h", "median_latency_s"]


def table(s, names):
    t = summ[s].loc[[n for n in names if n in summ[s].index]]
    out = pd.DataFrame(index=t.index)
    for c in COLS:
        out[c] = t[f"{c}_mean"].map("{:.3f}".format) + " ± " + t[f"{c}_std"].map("{:.3f}".format)
    out["crises détectées"] = t.detected.astype(int).astype(str) + " / " + t.n_seizures.astype(int).astype(str)
    out["patients"] = t.n_patients
    return out

# %% [markdown]
# ## 1. Quelle représentation du signal apporte le plus ? (E1 à E5 et familles seules)
#
# Moyenne ± écart-type sur les patients. FA/24 h = fausses alarmes par 24 h d'interictal ; latence en secondes.

# %%
REP = ["E1a_FFT_SVM", "E1b_Welch_SVM", "E2_STFT_SVM", "E3_DWT_SVM", "E4_DWT_RF", "E5_Hybrid_XGB",
       "F_Time_SVM", "F_Nonlin_SVM", "F_Hjorth_SVM"]
for s in per:
    print(f"Schéma {s}"); display(table(s, REP))

# %%
fig, axes = plt.subplots(len(per), 3, figsize=(17, 4.5 * len(per)), squeeze=False)
for row, s in zip(axes, per):
    d = per[s][per[s].experiment.isin(REP)]
    for a, m, lab in zip(row, ["roc_auc", "event_sensitivity", "fa_per_24h"],
                         ["ROC-AUC (fenêtres)", "sensibilité événementielle", "fausses alarmes / 24 h"]):
        sns.boxplot(d, x="experiment", y=m, order=REP, ax=a, fliersize=2, color="lightsteelblue")
        sns.stripplot(d, x="experiment", y=m, order=REP, ax=a, size=3, color="k", alpha=0.5)
        a.set(title=f"Schéma {s} — {lab}", xlabel="", ylabel="")
        a.tick_params(axis="x", rotation=60)
        if m == "fa_per_24h": a.set_yscale("symlog")
plt.tight_layout(); plt.savefig(FIG / "06_representations.png", dpi=150); plt.show()

# %% [markdown]
# **Test statistique.** Comparaison appariée par patient (test de Wilcoxon signé) des ROC-AUC entre
# représentations, à classifieur fixé (SVM RBF). Avec 10 à 23 patients, seuls des écarts nets seront significatifs.

# %%
def paired(s, a, b, metric="roc_auc"):
    d = per[s].pivot(index="patient", columns="experiment", values=metric)[[a, b]].dropna()
    if len(d) < 5 or np.allclose(d[a], d[b]):
        return np.nan, len(d), np.nan
    return wilcoxon(d[a], d[b]).pvalue, len(d), (d[a] - d[b]).median()

rows = []
for s in per:
    for a, b in [("E1b_Welch_SVM", "E1a_FFT_SVM"), ("E2_STFT_SVM", "E1b_Welch_SVM"), ("E3_DWT_SVM", "E1b_Welch_SVM"),
                 ("E4_DWT_RF", "E3_DWT_SVM"), ("E5_Hybrid_XGB", "E4_DWT_RF"), ("E5_Hybrid_XGB", "E3_DWT_SVM")]:
        p, n, dm = paired(s, a, b)
        rows.append({"schéma": s, "comparaison": f"{a} vs {b}", "n patients": n, "écart médian AUC": dm, "p (Wilcoxon)": p})
pd.DataFrame(rows).round(4)

# %% [markdown]
# **Lecture (résultats obtenus, 23 patients).**
# - **Schéma A** : toutes les représentations atteignent une ROC-AUC moyenne de 0,97 à 0,98 ; les écarts sont de
#   l'ordre du millième. Welch fait mieux que le périodogramme de façon faible mais systématique (écart médian
#   0,001, p = 0,0001), ce qui confirme la réduction de variance mesurée en notebook 03. Sur les événements, 186 à
#   193 crises sur 198 sont détectées ; le classifieur change surtout le taux de fausses alarmes (17/24 h pour
#   DWT + Random Forest contre 47/24 h pour DWT + SVM).
# - **Schéma B** : les écarts deviennent significatifs. La STFT dépasse Welch (+0,013 d'AUC médiane, p = 0,0002),
#   la DWT est en dessous de Welch avec un SVM mais remonte avec une forêt aléatoire (+0,042, p = 0,005).
#   Le jeu hybride + XGBoost obtient la meilleure AUC (0,872) mais ne détecte que 101 crises sur 198.
# - Les entropies seules (F_Nonlin) sont nettement inférieures dans les deux schémas.

# %% [markdown]
# ## 2. Quel classifieur ? (jeu hybride, hyperparamètres réglés par validation croisée interne groupée)

# %%
MOD = ["M_LR", "M_SVM_linear", "M_SVM_rbf", "M_SVM_poly", "M_RF", "M_XGB", "M_KNN"]
for s in per:
    print(f"Schéma {s}"); display(table(s, MOD))

# %%
fig, axes = plt.subplots(1, len(per), figsize=(8 * len(per), 5), squeeze=False)
for a, s in zip(axes[0], per):
    t = summ[s].loc[[m for m in MOD if m in summ[s].index]]
    a.errorbar(t["fa_per_24h_mean"], t["event_sensitivity_mean"], xerr=t["fa_per_24h_std"], yerr=t["event_sensitivity_std"],
               fmt="o", alpha=0.4, c="gray")
    for n, r in t.iterrows():
        a.scatter(r["fa_per_24h_mean"], r["event_sensitivity_mean"], s=60)
        a.annotate(n.replace("M_", ""), (r["fa_per_24h_mean"], r["event_sensitivity_mean"]), xytext=(5, 5), textcoords="offset points")
    a.set(xscale="symlog", xlabel="fausses alarmes / 24 h (moyenne patients)", ylabel="sensibilité événementielle",
          title=f"Schéma {s} : compromis détection / fausses alarmes")
plt.tight_layout(); plt.savefig(FIG / "06_models_tradeoff.png", dpi=150); plt.show()

# %% [markdown]
# **Lecture.** En schéma A, XGBoost et Random Forest ont la meilleure AUC (0,979 et 0,978) ; la Random Forest
# produit le moins de fausses alarmes (23/24 h) au prix d'une sensibilité par fenêtre plus faible. Les modèles
# linéaires (LR, SVM linéaire) ont la sensibilité la plus haute mais 2 à 4 fois plus de fausses alarmes. En
# schéma B, les modèles à arbres restent en tête (AUC 0,887 et 0,879) ; tous les modèles perdent environ
# 0,1 d'AUC et la moitié des crises détectées.

# %% [markdown]
# ## 3. La sélection de variables ou la PCA aident-elles ? (SVM RBF, jeu hybride)

# %%
SEL = ["S_none", "S_anova", "S_mi", "S_trees", "S_pca"]
for s in per:
    print(f"Schéma {s}"); display(table(s, SEL))

# %% [markdown]
# **Lecture.** Avec un SVM RBF, garder toutes les variables restantes après le filtre de corrélation (S_none)
# donne la même AUC que les sélections à 100 variables en schéma A (0,977 contre 0,977 à 0,979) mais deux fois
# moins de fausses alarmes (23/24 h contre 40 à 53), et la meilleure AUC en schéma B (0,865 contre 0,822 à
# 0,842). Sélectionner sur un train de quelques milliers de fenêtres n'apporte donc rien ici. La PCA à
# 30 composantes est intermédiaire. La sélection sert surtout à réduire le coût et à interpréter.

# %% [markdown]
# ## 4. Intra-patient contre inter-patients (hypothèse H4)

# %%
if len(per) == 2:
    common = sorted(set(summ["A"].index) & set(summ["B"].index))
    comp = pd.DataFrame({"A_auc": summ["A"].loc[common, "roc_auc_mean"], "B_auc": summ["B"].loc[common, "roc_auc_mean"],
                         "A_sens_evt": summ["A"].loc[common, "event_sensitivity_mean"],
                         "B_sens_evt": summ["B"].loc[common, "event_sensitivity_mean"],
                         "A_FA24h": summ["A"].loc[common, "fa_per_24h_mean"], "B_FA24h": summ["B"].loc[common, "fa_per_24h_mean"]})
    display(comp.round(3))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(comp.B_auc, comp.A_auc)
    for n, r in comp.iterrows(): ax.annotate(n, (r.B_auc, r.A_auc), fontsize=7)
    ax.plot([0.5, 1], [0.5, 1], "k--"); ax.set(xlabel="AUC inter-patients (B)", ylabel="AUC spécifique au patient (A)",
                                              title="Chaque point : une expérience")
    plt.tight_layout(); plt.savefig(FIG / "06_A_vs_B.png", dpi=150); plt.show()

# %% [markdown]
# **Remarque méthodologique.** Les résultats du schéma A portent sur les patients ayant au moins 3 enregistrements
# avec crise, ceux du schéma B sur tous les patients : la comparaison directe des moyennes est indicative. La
# comparaison patient par patient est faite dans le notebook 07.
