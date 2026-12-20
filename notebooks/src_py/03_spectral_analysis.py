# %% [markdown]
# # 03 — Analyse spectrale : FFT, périodogramme, Welch, STFT
#
# **Questions.**
# 1. Le périodogramme est-il un estimateur fiable de la DSP sur une fenêtre de 2 s, comparé à Welch ?
# 2. Quelles bandes de fréquence séparent le mieux l'ictal de l'interictal, et est-ce le même chose pour tous les patients ?
# 3. Quelle longueur de fenêtre STFT montre le mieux l'évolution d'une crise ?
#
# **Rappels.** Périodogramme : P(f) = |X(f)|² / (fs Σw²), variance ≈ S(f)², non consistant.
# Welch : moyenne de K périodogrammes recouvrants, variance ≈ S(f)²/K, résolution fs/L.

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

from src import config
from src.data_loader import parse_summary, load_record
from src.preprocessing import preprocess, segment, window_labels
from src.spectral_analysis import periodogram_psd, welch_psd, stft_spectrogram
from src.classification import load_features, feature_columns

sns.set_theme(style="whitegrid")
FIG = config.FIGURES_DIR
FS = config.FS

# %% [markdown]
# ## 1. Périodogramme ou Welch : quelle variance d'estimation ?
#
# On estime la DSP de 300 fenêtres interictales consécutives de 2 s (canal C3-P3, chb01_03, hors crise). Si
# le signal est localement stationnaire, la dispersion des estimations d'une fenêtre à l'autre mesure la variance de
# l'estimateur. Indicateur : coefficient de variation (écart-type / moyenne) par fréquence.

# %%
rec = parse_summary("chb01")["chb01_03.edf"]
x, fs, ch = load_record(rec)
y = preprocess(x, fs)
W, t = segment(y, fs, 2.0, 2.0, start=600, stop=1200)
k = ch.index("C3-P3")
fP, PP = periodogram_psd(W[:, k], fs)
fW, PW = welch_psd(W[:, k], fs, nperseg=256)
cv_p = PP.std(0) / PP.mean(0)
cv_w = PW.std(0) / PW.mean(0)
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].semilogy(fP, PP[0], lw=0.8, label="périodogramme (1 fenêtre)")
ax[0].semilogy(fW, PW[0], lw=1.5, label="Welch (1 fenêtre, 3 segments)")
ax[0].semilogy(fW, PW.mean(0), "k--", lw=1, label="moyenne sur 300 fenêtres")
ax[0].set(xlim=(0, 45), xlabel="Hz", ylabel="µV²/Hz", title="Estimations sur une fenêtre de 2 s"); ax[0].legend()
mP, mW = (fP > 1) & (fP < 40), (fW > 1) & (fW < 40)
ax[1].plot(fP[mP], cv_p[mP], label=f"périodogramme (moyenne {cv_p[mP].mean():.2f})")
ax[1].plot(fW[mW], cv_w[mW], label=f"Welch (moyenne {cv_w[mW].mean():.2f})")
ax[1].set(xlabel="Hz", ylabel="écart-type / moyenne", title="Variabilité d'une fenêtre à l'autre"); ax[1].legend()
plt.tight_layout(); plt.savefig(FIG / "03_periodogram_vs_welch.png", dpi=150); plt.show()

# %% [markdown]
# **Lecture.** Pour un processus gaussien, le CV du périodogramme est proche de 1 à chaque fréquence ; Welch le
# réduit d'un facteur proche de √K, au prix d'une résolution de 1 Hz au lieu de 0,5 Hz. La variabilité
# résiduelle de Welch reflète aussi la non-stationnarité réelle du signal. Les puissances de bande, intégrées sur
# plusieurs Hz, sont donc mieux estimées par Welch : c'est l'estimateur retenu pour la famille « freq ».

# %% [markdown]
# ## 2. Quelles bandes distinguent l'ictal de l'interictal, patient par patient ?
#
# Mesure de séparation : **AUC univariée** de chaque puissance relative de bande (moyennée sur les 18 canaux),
# calculée par patient. AUC = 0,5 : aucune séparation ; > 0,5 : plus élevée en crise ; < 0,5 : plus basse.

# %%
from sklearn.metrics import roc_auc_score
cols = [c for c in feature_columns(load_features(["chb01"]).head(1), ["freq"]) if "__rbp_" in c or "__log_total" in c or "spectral_entropy" in c or "dominant" in c]
df = load_features(columns=cols)
df = df[(df.label >= 0) & ~df.extra]
names = sorted(set(c.split("__")[1] for c in cols))
rows = []
for p, g in df.groupby("patient"):
    if g.label.sum() < 10: continue
    for n in names:
        v = g[[c for c in cols if c.split("__")[1] == n]].mean(axis=1)
        rows.append({"patient": p, "variable": n, "AUC": roc_auc_score(g.label, v)})
auc = pd.DataFrame(rows).pivot(index="variable", columns="patient", values="AUC")
fig, ax = plt.subplots(figsize=(14, 4.5))
sns.heatmap(auc, cmap="RdBu_r", center=0.5, vmin=0, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
ax.set_title("AUC univariée par patient (moyenne des 18 canaux)")
plt.tight_layout(); plt.savefig(FIG / "03_band_auc_by_patient.png", dpi=150); plt.show()
auc.T.describe().loc[["mean", "std", "min", "max"]].round(2)

# %% [markdown]
# **Lecture.** Le tableau donne, pour chaque bande, la moyenne et la dispersion de l'AUC entre patients. Une
# variable utile pour un modèle **inter-patients** doit avoir une AUC du même côté de 0,5 chez tous les patients ;
# une variable dont le signe change selon le patient ne peut servir qu'à un modèle **spécifique au patient**.

# %% [markdown]
# ## 3. Quelle résolution STFT pour suivre une crise ?

# %%
s, e = rec.seizures[0]
seg = y[ch.index("T7-P7"), int((s - 40) * fs):int((e + 40) * fs)]
fig, ax = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
for a, L in zip(ax, [64, 256, 1024]):
    f, tt, S = stft_spectrogram(seg, fs, nperseg=L, noverlap=L * 7 // 8)
    m = f <= 30
    a.pcolormesh(tt + s - 40, f[m], 10 * np.log10(S[m] + 1e-6), shading="auto", cmap="viridis")
    a.axvline(s, c="r", ls="--"); a.axvline(e, c="r", ls="--")
    a.set(title=f"L = {L} ({L / fs:.2f} s) : Δf = {fs / L:.2f} Hz", xlabel="Temps (s)")
ax[0].set_ylabel("Hz")
plt.tight_layout(); plt.savefig(FIG / "03_stft_resolution.png", dpi=150); plt.show()

# %% [markdown]
# **Lecture.** Une fenêtre courte (0,25 s) localise bien le début de crise mais étale les raies (Δf = 4 Hz) ;
# une fenêtre longue (4 s) résout la fréquence dominante et son glissement vers les basses fréquences, mais
# brouille le début. 1 s est un compromis. Dans les caractéristiques « stft », des sous-fenêtres de 0,5 s
# décrivent la variation de la puissance de bande **à l'intérieur** de chaque fenêtre de 2 s.
#
# ## Critères de validation
# - la réduction de variance de Welch est mesurée, pas supposée ;
# - les bandes discriminantes sont identifiées par patient, avec leur variabilité.
