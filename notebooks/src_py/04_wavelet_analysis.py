# %% [markdown]
# # 04 — Analyse en ondelettes : DWT, choix de l'ondelette mère et du niveau, CWT
#
# **Questions.**
# 1. Comment l'énergie d'une crise se répartit-elle dans les sous-bandes DWT ?
# 2. L'ondelette mère (Daubechies, Symlets, Coiflets) et le niveau de décomposition changent-ils la séparation ictal / interictal ?
# 3. Que montre la CWT que la DWT ne montre pas ?
#
# **Rappel.** DWT (algorithme de Mallat) : à chaque niveau j, filtrage passe-bas h / passe-haut g puis
# décimation par 2. À fs = 256 Hz : D1 64–128 Hz, D2 32–64, D3 16–32, D4 8–16, D5 4–8, A5 0–4 Hz.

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
import pywt
from sklearn.metrics import roc_auc_score

from src import config
from src.data_loader import list_records, parse_summary, load_record
from src.preprocessing import preprocess, segment, window_labels
from src.wavelet_analysis import dwt_decompose, dwt_band_edges, subband_energy, cwt_scalogram

sns.set_theme(style="whitegrid")
FIG = config.FIGURES_DIR

# %% [markdown]
# ## 1. Décomposition d'une crise (chb01_03, canal T7-P7)

# %%
rec = parse_summary("chb01")["chb01_03.edf"]
x, fs, ch = load_record(rec)
y = preprocess(x, fs)
s, e = rec.seizures[0]
seg = y[ch.index("T7-P7"), int((s - 30) * fs):int((e + 30) * fs)]
coeffs = dwt_decompose(seg, "db4", 5)
edges = dwt_band_edges(fs, 5)
fig, ax = plt.subplots(len(coeffs) + 1, 1, figsize=(13, 10), sharex=True)
tt = np.arange(len(seg)) / fs + s - 30
ax[0].plot(tt, seg, lw=0.5, c="k"); ax[0].set_ylabel("signal")
for a, c, (n, (lo, hi)) in zip(ax[1:], coeffs, edges):
    a.plot(np.linspace(tt[0], tt[-1], len(c)), c, lw=0.6)
    a.set_ylabel(f"{n}\n{lo:.0f}–{hi:.0f} Hz", rotation=0, ha="right", va="center")
for a in ax: a.axvspan(s, e, color="r", alpha=0.1)
ax[-1].set_xlabel("Temps (s)")
plt.suptitle("DWT db4, 5 niveaux"); plt.tight_layout(); plt.savefig(FIG / "04_dwt_decomposition.png", dpi=150); plt.show()

# %% [markdown]
# **Lecture.** Les coefficients D3 à A5 (0–32 Hz) s'amplifient pendant la crise, D1 et D2 (au-delà de 32 Hz,
# atténués par le filtre à 40 Hz) restent faibles. La DWT localise ces changements dans le temps à chaque échelle,
# avec une résolution temporelle plus fine pour les hautes fréquences.

# %% [markdown]
# ## 2. Ondelette mère et niveau : quelle configuration sépare le mieux ?
#
# Pour chaque configuration, on calcule les énergies relatives des sous-bandes sur des fenêtres de 2 s
# (5 patients de développement, fenêtres ictales et interictales des fichiers avec crise), puis l'AUC univariée
# de chaque sous-bande. Score de la configuration : **AUC maximale |AUC − 0,5| + 0,5** moyennée sur les canaux et patients.

# %%
DEV = ["chb01", "chb03", "chb05", "chb08", "chb10"]
rng = np.random.default_rng(0)
data = {}
for c in DEV:
    Ws, ys = [], []
    for r in [r for r in list_records(c) if r.has_seizure and r.path.exists()]:
        xx, fs, _ = load_record(r)
        yy = preprocess(xx, fs)
        W, t = segment(yy, fs, 2.0, 2.0)
        lab = window_labels(t, 2.0, r.seizures, buffer_sec=600)
        i1 = np.where(lab == 1)[0]
        i0 = rng.choice(np.where(lab == 0)[0], min(len(np.where(lab == 0)[0]), 5 * len(i1)), replace=False)
        Ws.append(W[np.r_[i1, i0]]); ys.append(np.r_[np.ones(len(i1)), np.zeros(len(i0))])
    data[c] = (np.concatenate(Ws), np.concatenate(ys))
    print(c, data[c][0].shape, int(data[c][1].sum()), "fenêtres ictales")

# %%
rows = []
for wav in ["db2", "db4", "db8", "sym4", "sym8", "coif2", "coif4"]:
    for lev in [3, 4, 5, 6]:
        for c, (W, yv) in data.items():
            E = subband_energy(pywt.wavedec(W, wav, level=lev, axis=-1))
            R = E / E.sum(-1, keepdims=True)           # [n, C, lev+1]
            sep = np.array([[abs(roc_auc_score(yv, R[:, ci, b]) - 0.5) + 0.5 for b in range(R.shape[-1])]
                            for ci in range(R.shape[1])])
            rows.append({"ondelette": wav, "niveau": lev, "patient": c, "AUC_max": sep.max(1).mean(),
                         "AUC_moy": sep.mean()})
res = pd.DataFrame(rows)
tab = res.groupby(["ondelette", "niveau"])["AUC_max"].mean().unstack()
fig, ax = plt.subplots(figsize=(7, 4))
sns.heatmap(tab, annot=True, fmt=".3f", cmap="mako", ax=ax)
ax.set_title("Meilleure sous-bande : AUC moyenne (canaux, patients)")
plt.tight_layout(); plt.savefig(FIG / "04_wavelet_choice.png", dpi=150); plt.show()
print(res.groupby("ondelette")["AUC_max"].mean().sort_values(ascending=False).round(3))
print(res.groupby("niveau")["AUC_max"].mean().round(3))

# %% [markdown]
# **Lecture (résultats obtenus sur les 5 patients de développement).** Les écarts entre ondelettes mères sont
# faibles : de 0,781 (coif4) à 0,801 (sym4), db4 à 0,800. Le niveau compte davantage : 0,770 au niveau 3 contre
# 0,808 au niveau 4 et 0,802 au niveau 5. Au niveau 3, l'approximation A3 (0–16 Hz) mélange delta, theta et
# alpha ; à partir du niveau 4, theta et delta sont isolés. Le niveau 5 est conservé (écart de 0,006 avec le
# niveau 4, négligeable devant la variabilité entre patients) car il sépare delta (A5, 0–4 Hz) et theta
# (D5, 4–8 Hz), ce qui rend les énergies interprétables. Les ondelettes courtes et peu régulières (db4, sym4)
# font légèrement mieux que les plus longues (db8, coif4), cohérent avec le caractère transitoire des
# décharges (pointes, ondes aiguës).

# %% [markdown]
# ## 3. CWT : le scalogramme d'une crise

# %%
seg2 = seg[: int(len(seg))]
f, P = cwt_scalogram(seg2[:: 2], fs / 2, fmin=1, fmax=40, n_freqs=60)
fig, ax = plt.subplots(figsize=(13, 4))
ax.pcolormesh(np.arange(P.shape[1]) * 2 / fs + s - 30, f, 10 * np.log10(P + 1e-6), shading="auto", cmap="viridis")
ax.set_yscale("log"); ax.set(xlabel="Temps (s)", ylabel="Hz (échelle log)", title="Scalogramme de Morlet (cmor1.5-1.0)")
ax.axvline(s, c="r", ls="--"); ax.axvline(e, c="r", ls="--")
plt.tight_layout(); plt.savefig(FIG / "04_cwt_scalogram.png", dpi=150); plt.show()

# %% [markdown]
# **Lecture.** La CWT donne une résolution continue en échelle : on y suit le glissement de la fréquence
# dominante pendant la crise sans le pavage dyadique de la DWT. Très redondante (60 échelles × N échantillons),
# elle sert à l'interprétation ; les caractéristiques de classification utilisent la DWT, de coût O(N).
#
# ## Critères de validation
# - les sous-bandes DWT correspondent aux bandes attendues ;
# - le choix de l'ondelette et du niveau est justifié par une mesure de séparation sur des données réelles.
