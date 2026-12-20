# %% [markdown]
# # 01 — Exploration des données CHB-MIT
#
# **Objectif scientifique.** Vérifier ce que contiennent réellement les données avant tout traitement :
# combien de crises et de quelle durée, à quoi ressemble une crise dans le signal, comment se distribuent
# les amplitudes, et quelle est la fréquence du bruit secteur (50 ou 60 Hz).
#
# Chaque figure répond à une question posée dans le titre de la section.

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
from scipy import stats

from src import config
from src.data_loader import list_records, parse_summary, load_record, seizure_mask
from src.spectral_analysis import welch_psd

sns.set_theme(style="whitegrid", context="notebook")
FIG = config.FIGURES_DIR
FIG.mkdir(parents=True, exist_ok=True)
CASES = [f"chb{i:02d}" for i in range(1, 25)]

# %% [markdown]
# ## 1. Inventaire : combien de crises, de quelle durée, chez qui ?
#
# Les étiquettes viennent des fichiers `chbXX-summary.txt` (les EDF ne contiennent pas d'annotations de crise).

# %%
rows = []
for c in CASES:
    for r in list_records(c):
        for s, e in r.seizures:
            rows.append({"case": c, "record": r.name, "start": s, "end": e, "duration": e - s})
sz = pd.DataFrame(rows)
info = pd.read_csv(config.DATA_RAW / "SUBJECT-INFO", sep="\t", skipinitialspace=True).dropna(how="all")
info.columns = [c.strip() for c in info.columns]
inv = sz.groupby("case").agg(n_seizures=("duration", "size"), median_duration=("duration", "median"),
                             total_ictal_s=("duration", "sum"))
inv["n_files_total"] = [len(list_records(c)) for c in inv.index]
print(f"{len(sz)} crises, durée médiane {sz.duration.median():.1f} s, "
      f"min {sz.duration.min():.0f} s, max {sz.duration.max():.0f} s")
inv

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
inv["n_seizures"].plot.bar(ax=ax[0], color="#4C72B0")
ax[0].set(title="Nombre de crises par cas", xlabel="", ylabel="crises")
sns.boxplot(data=sz, x="case", y="duration", ax=ax[1], color="#DD8452", fliersize=2)
ax[1].set_yscale("log"); ax[1].set(title="Durée des crises par cas (échelle log)", xlabel="", ylabel="s")
for a in ax: a.tick_params(axis="x", rotation=90)
plt.tight_layout(); plt.savefig(FIG / "01_inventory.png", dpi=150); plt.show()

# %% [markdown]
# **Lecture.** Le nombre de crises varie d'un facteur 13 entre cas (3 à 40) et la durée médiane d'un facteur
# supérieur à 10 (chb16 : crises de quelques secondes ; chb08 : plusieurs minutes). Un modèle entraîné sur
# toutes les fenêtres poolées serait dominé par chb12 et chb15 : les résultats seront donc **moyennés par patient**.

# %% [markdown]
# ## 2. À quoi ressemble une crise ? (chb01_03, crise de 2996 à 3036 s)

# %%
rec = parse_summary("chb01")["chb01_03.edf"]
x, fs, ch = load_record(rec)
s, e = rec.seizures[0]
t0, t1 = s - 30, e + 30
i0, i1 = int(t0 * fs), int(t1 * fs)
tt = np.arange(i0, i1) / fs
fig, ax = plt.subplots(figsize=(13, 9))
off = 0
for k in range(len(ch)):
    sig = x[k, i0:i1]
    ax.plot(tt, sig - off, lw=0.5, color="k")
    ax.text(t0 - 1, -off, ch[k], ha="right", va="center", fontsize=8)
    off += 300
ax.axvspan(s, e, color="red", alpha=0.12, label="crise annotée")
ax.set(xlim=(t0, t1), yticks=[], xlabel="Temps (s)", title="chb01_03 : 18 canaux bipolaires, ±30 s autour de la crise (décalage 300 µV)")
ax.legend(loc="upper right")
plt.tight_layout(); plt.savefig(FIG / "01_seizure_example.png", dpi=150); plt.show()

# %% [markdown]
# **Lecture.** Au début de la crise apparaît une activité rythmique d'amplitude croissante, d'abord sur une
# partie des canaux puis plus diffuse ; elle ralentit avant de s'arrêter. C'est le caractère **non stationnaire**
# et **spatialement évolutif** décrit en Phase 1, qui motive l'analyse temps-fréquence et les caractéristiques par canal.

# %% [markdown]
# ## 3. Les amplitudes ictales et interictales ont-elles la même distribution ?
#
# On compare, sur les 5 patients de développement, la distribution des échantillons (canal FP1-F7) pendant
# les crises et hors crise (au moins 30 min avant ou après), ainsi que le kurtosis par fenêtre de 2 s.

# %%
DEV = ["chb01", "chb03", "chb05", "chb08", "chb10"]
amp, kur = [], []
rng = np.random.default_rng(0)
for c in DEV:
    for r in [r for r in list_records(c) if r.has_seizure and r.path.exists()][:3]:
        xx, fs, _ = load_record(r)
        m = seizure_mask(xx.shape[1], fs, r.seizures)
        far = np.ones_like(m)
        for a, b in r.seizures:
            far[max(0, int((a - 1800) * fs)):int((b + 1800) * fs)] = False
        for lab, mask in [("ictal", m), ("interictal", far)]:
            v = xx[0, mask]
            if len(v) < 512: continue
            amp.append(pd.DataFrame({"µV": rng.choice(v, min(20000, len(v)), replace=False), "classe": lab, "cas": c}))
            w = v[: len(v) // 512 * 512].reshape(-1, 512)
            kur.append(pd.DataFrame({"kurtosis": stats.kurtosis(w, axis=1, fisher=False), "classe": lab, "cas": c}))
amp, kur = pd.concat(amp, ignore_index=True), pd.concat(kur, ignore_index=True)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(amp, x="µV", hue="classe", stat="density", common_norm=False, bins=200, ax=ax[0], element="step")
ax[0].set(xlim=(-400, 400), title="Distribution des amplitudes (FP1-F7)")
sns.boxplot(amp.assign(abs_uV=amp["µV"].abs()), x="cas", y="abs_uV", hue="classe", ax=ax[1], fliersize=0)
ax[1].set(ylim=(0, 300), title="|amplitude| par cas", ylabel="|µV|")
sns.boxplot(kur, x="cas", y="kurtosis", hue="classe", ax=ax[2], fliersize=0)
ax[2].set(ylim=(1, 8), title="Kurtosis par fenêtre de 2 s")
ax[2].axhline(3, ls="--", c="gray")
plt.tight_layout(); plt.savefig(FIG / "01_amplitude_distributions.png", dpi=150); plt.show()
print(amp.groupby(["cas", "classe"])["µV"].std().unstack().round(1))

# %% [markdown]
# **Lecture.** L'écart-type des amplitudes est plus élevé en crise chez la plupart des patients, mais le
# rapport varie d'un cas à l'autre et les distributions se recouvrent : l'amplitude seule ne suffit pas.
# Le kurtosis interictal est proche de 3 (gaussien) avec une queue lourde due aux artefacts ; il ne sépare
# pas proprement les classes. D'où l'intérêt des descripteurs spectraux et non linéaires.

# %% [markdown]
# ## 4. Le bruit secteur est-il à 50 ou à 60 Hz ?
#
# DSP de Welch moyenne sur le signal **brut** (non filtré) de quelques enregistrements de chaque patient.

# %%
fig, ax = plt.subplots(figsize=(10, 4))
peaks = {}
for c in DEV + ["chb12", "chb15", "chb20"]:
    recs = [r for r in list_records(c) if r.path.exists()][:2]
    Ps = []
    for r in recs:
        try:
            xx, fs, _ = load_record(r)
        except KeyError:
            continue
        f, P = welch_psd(xx[:, : int(600 * fs)], fs, nperseg=int(4 * fs))
        Ps.append(P.mean(0))
    if not Ps: continue
    P = np.mean(Ps, 0)
    ax.semilogy(f, P, lw=0.8, label=c)
    peaks[c] = {hz: P[np.argmin(abs(f - hz))] / np.median(P[(f > hz - 5) & (f < hz + 5)]) for hz in (50, 60)}
ax.axvline(50, ls=":", c="gray"); ax.axvline(60, ls="--", c="red")
ax.set(xlim=(0, 128), xlabel="Fréquence (Hz)", ylabel="µV²/Hz", title="DSP brute moyenne (10 premières minutes)")
ax.legend(ncol=4, fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "01_line_noise.png", dpi=150); plt.show()
pd.DataFrame(peaks).T.rename(columns={50: "rapport pic/voisinage 50 Hz", 60: "rapport pic/voisinage 60 Hz"}).round(2)

# %% [markdown]
# **Lecture.** Le rapport entre la DSP à la fréquence testée et la médiane de son voisinage (±5 Hz) mesure la
# présence d'un pic. Le tableau ci-dessus permet de vérifier si un pic existe à 60 Hz (réseau américain) et
# non à 50 Hz ; c'est le critère retenu pour placer le notch à 60 Hz. Le passe-bas à 40 Hz atténue de toute façon
# cette zone : le notch est une sécurité.
#
# ## Critères de validation de cette étape
# - les 198 crises sont retrouvées à partir des summary ;
# - une crise connue (chb01_03) est visible au bon instant ;
# - la fréquence du secteur est vérifiée sur les données.
