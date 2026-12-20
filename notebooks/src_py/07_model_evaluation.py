# %% [markdown]
# # 07 — Évaluation : du classifieur de fenêtres au détecteur de crises
#
# **Questions.**
# 1. Comment les performances varient-elles d'un patient à l'autre ?
# 2. Quelle différence entre performance par fenêtre et détection de crises réelles ?
# 3. Quel compromis sensibilité / fausses alarmes selon le seuil ? Quelle latence ?
#
# Modèles étudiés : le meilleur modèle hybride de chaque schéma (choisi sur la ROC-AUC moyenne parmi les
# expériences M_*). Choisir le modèle sur les mêmes plis que ceux où on le rapporte introduit un léger biais
# optimiste ; il est signalé comme limite.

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
from sklearn.metrics import roc_curve, confusion_matrix

from src import config
from src.data_loader import get_seizure_intervals
from src.evaluation import evaluate_predictions

sns.set_theme(style="whitegrid")
FIG, MET = config.FIGURES_DIR, config.METRICS_DIR
SZ = {}
for i in range(1, 25):
    SZ.update(get_seizure_intervals(f"chb{i:02d}"))
best = {}
for s in "AB":
    f = MET / f"summary_{s}.csv"
    if f.exists():
        t = pd.read_csv(f, index_col=0)
        t = t[t.index.str.startswith("M_")]
        best[s] = t["roc_auc_mean"].idxmax()
print("meilleurs modèles :", best)
preds = {s: pd.read_parquet(MET / "preds" / f"{s}_{m}.parquet") for s, m in best.items()}

# %% [markdown]
# ## 1. Résultats par patient

# %%
tabs = {}
for s, p in preds.items():
    rows = []
    for pat, g in p.groupby("patient"):
        wm, em, _ = evaluate_predictions(g, SZ)
        rows.append({"patient": pat, **{k: wm[k] for k in ["sensitivity", "specificity", "f1", "roc_auc"]},
                     **{k: em[k] for k in ["n_seizures", "detected", "event_sensitivity", "fa_per_24h", "median_latency_s", "hours"]}})
    tabs[s] = pd.DataFrame(rows).set_index("patient")
    print(f"Schéma {s} ({best[s]})"); display(tabs[s].round(3))
    tabs[s].to_csv(MET / f"best_model_per_patient_{s}.csv")

# %%
fig, axes = plt.subplots(len(tabs), 1, figsize=(14, 4 * len(tabs)), squeeze=False)
for a, (s, t) in zip(axes[:, 0], tabs.items()):
    x = np.arange(len(t))
    a.bar(x - 0.2, t.roc_auc, 0.4, label="ROC-AUC (fenêtres)")
    a.bar(x + 0.2, t.event_sensitivity, 0.4, label="sensibilité événementielle")
    a2 = a.twinx(); a2.plot(x, t.fa_per_24h, "kD", label="FA / 24 h"); a2.set_ylabel("FA / 24 h"); a2.set_yscale("symlog")
    a.set_xticks(x, t.index, rotation=60); a.set_ylim(0, 1.05); a.set_title(f"Schéma {s} — {best[s]}")
    a.legend(loc="lower left"); a2.legend(loc="lower right")
plt.tight_layout(); plt.savefig(FIG / "07_per_patient.png", dpi=150); plt.show()

# %% [markdown]
# ## 2. Courbes ROC par patient et matrice de confusion globale

# %%
fig, axes = plt.subplots(1, 2 * len(preds), figsize=(7 * len(preds) * 2 / 1.5, 4.5), squeeze=False)
for i, (s, p) in enumerate(preds.items()):
    a = axes[0, 2 * i]
    q = p[p.label >= 0]
    for pat, g in q.groupby("patient"):
        if g.label.nunique() < 2: continue
        fpr, tpr, _ = roc_curve(g.label, g.proba)
        a.plot(fpr, tpr, lw=0.8, alpha=0.7)
    a.plot([0, 1], [0, 1], "k--", lw=0.8); a.set(xscale="log", xlim=(1e-4, 1), xlabel="1 − spécificité (log)", ylabel="sensibilité",
                                               title=f"ROC par patient — schéma {s}")
    cm = confusion_matrix(q.label, (q.proba >= 0.5).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0, 2 * i + 1], cbar=False,
                xticklabels=["prédit 0", "prédit 1"], yticklabels=["réel 0", "réel 1"])
    axes[0, 2 * i + 1].set_title(f"Confusion (toutes fenêtres) — schéma {s}")
plt.tight_layout(); plt.savefig(FIG / "07_roc_confusion.png", dpi=150); plt.show()

# %% [markdown]
# **Lecture.** L'axe des faux positifs est logarithmique : avec ~1 800 fenêtres interictales par heure, une
# spécificité de 99 % donne encore ~18 fenêtres positives par heure. C'est pourquoi la spécificité par fenêtre
# ne suffit pas et que le lissage événementiel est indispensable.

# %% [markdown]
# **Lecture.** En schéma B, les échecs se concentrent sur quelques patients (chb12 à chb16 : 0 à 2 crises
# détectées) alors que d'autres (chb02, chb07, chb10, chb22, chb24) sont bien détectés sans les avoir vus à
# l'entraînement. Plusieurs patients ont une AUC élevée mais une sensibilité faible au seuil 0,5 : le score
# ordonne bien les fenêtres, mais le seuil appris sur les autres patients ne leur convient pas.

# %% [markdown]
# ## 3. Fenêtres contre événements : effet du seuil et du lissage

# %%
rows = []
for s, p in preds.items():
    for thr in [0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
        for k in [1, 2, 3]:
            wm, em, _ = evaluate_predictions(p, SZ, threshold=thr, k=k, n=3)
            rows.append({"schéma": s, "seuil": thr, "k sur 3": k, "spécificité fenêtres": wm["specificity"],
                         "sensibilité fenêtres": wm["sensitivity"], "sensibilité événements": em["event_sensitivity"],
                         "FA / 24 h": em["fa_per_24h"], "latence médiane (s)": em["median_latency_s"]})
sweep = pd.DataFrame(rows)
sweep.to_csv(MET / "threshold_sweep.csv", index=False)
fig, axes = plt.subplots(1, len(preds), figsize=(7 * len(preds), 4.5), squeeze=False)
for a, s in zip(axes[0], preds):
    for k, g in sweep[sweep["schéma"] == s].groupby("k sur 3"):
        a.plot(g["FA / 24 h"], g["sensibilité événements"], marker="o", label=f"k = {k} sur 3")
        for _, r in g.iterrows():
            a.annotate(f"{r['seuil']}", (r["FA / 24 h"], r["sensibilité événements"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    a.set(xscale="log", xlabel="fausses alarmes / 24 h (poolées)", ylabel="sensibilité événementielle (poolée)",
          title=f"Schéma {s} : seuil (étiquettes) et lissage")
    a.legend()
plt.tight_layout(); plt.savefig(FIG / "07_threshold_tradeoff.png", dpi=150); plt.show()
sweep.round(3)

# %% [markdown]
# ## 4. Latence de détection

# %%
lat = []
for s, p in preds.items():
    _, _, per_rec = evaluate_predictions(p, SZ)
    lat += [{"schéma": s, "latence (s)": l} for r in per_rec for l in r["latencies"]]
lat = pd.DataFrame(lat)
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(lat, x="latence (s)", hue="schéma", bins=40, element="step", ax=ax)
ax.set_title("Latence = première alarme − début annoté (alarme datée à la fin de la fenêtre)")
plt.tight_layout(); plt.savefig(FIG / "07_latency.png", dpi=150); plt.show()
lat.groupby("schéma")["latence (s)"].describe().round(1)

# %% [markdown]
# ## 5. Exemple : flux continu d'un enregistrement

# %%
s0 = "A" if "A" in preds else list(preds)[0]
p = preds[s0]
rec = p[p.label == 1].groupby("record").size().idxmax()
g = p[p.record == rec].sort_values("t_start")
_, _, pr = evaluate_predictions(g, SZ)
fig, ax = plt.subplots(figsize=(14, 3.5))
ax.plot(g.t_start + 2, g.proba, lw=0.6)
for a_, b_ in SZ.get(rec, []): ax.axvspan(a_, b_, color="r", alpha=0.2)
for a_, b_ in pr[0]["alarms"]: ax.axvspan(a_, b_ + 1, color="orange", alpha=0.5)
ax.axhline(0.5, ls="--", c="k"); ax.set(xlabel="Temps (s)", ylabel="score", title=f"{rec} (schéma {s0}) — rouge : crise, orange : alarmes")
plt.tight_layout(); plt.savefig(FIG / "07_stream_example.png", dpi=150); plt.show()

# %% [markdown]
# ## Limites
# - sous-ensemble de données : tous les enregistrements avec crise + 3 sans crise par cas (le taux de fausses
#   alarmes est mesuré sur ces heures, pas sur la totalité des ~980 h) ;
# - le choix du meilleur modèle et du seuil sur les mêmes plis est légèrement optimiste ;
# - filtrage aller-retour non causal : en temps réel la latence serait un peu plus grande ;
# - la zone tampon de 30 min est appliquée à l'entraînement ; au test, toutes les heures sont évaluées.
