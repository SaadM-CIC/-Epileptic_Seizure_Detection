# %% [markdown]
# # 02 — Prétraitement : filtrage et fenêtrage
#
# **Objectif scientifique.** Choisir et justifier les filtres (type, ordre, fréquences de coupure), vérifier
# qu'ils n'altèrent pas la morphologie des crises, et définir le découpage en fenêtres.
#
# **Rappel théorique.** Un filtre IIR a pour fonction de transfert H(z) = B(z)/A(z).
# - *Butterworth* : |H(jω)|² = 1 / (1 + (ω/ωc)^{2N}), réponse maximalement plate, transition lente.
# - *Chebyshev I* : ondulation ε en bande passante, transition plus raide à ordre égal.
# - *Chebyshev II* : plat en bande passante, ondulation en bande atténuée.
#
# Le filtrage aller-retour (`sosfiltfilt`) applique H puis H inversé dans le temps : la réponse devient
# |H|² et la phase s'annule. Le début de crise n'est donc pas décalé.

# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import warnings
warnings.filterwarnings('ignore', category=UserWarning)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal

from src import config
from src.data_loader import parse_summary, load_record
from src.preprocessing import design_filter, frequency_response, apply_filter, notch, preprocess, segment, window_labels
from src.spectral_analysis import welch_psd

sns.set_theme(style="whitegrid")
FIG = config.FIGURES_DIR
FS = config.FS

# %% [markdown]
# ## 1. Quel filtre passe-bande choisir ?
#
# Comparaison de Butterworth, Chebyshev I (0,5 dB) et Chebyshev II (40 dB), ordre 4, bande 0,5–40 Hz :
# module (appliqué deux fois, donc |H|² en dB ×2), phase et retard de groupe d'un passage simple.

# %%
filters = {k: design_filter(k) for k in ["butter", "cheby1", "cheby2"]}
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for name, sos in filters.items():
    f, mag, ph = frequency_response(sos)
    ax[0].plot(f, 2 * mag, label=name)  # aller-retour
    ax[1].plot(f, ph, label=name)
    w, gd = signal.group_delay(signal.sos2tf(sos), w=2048, fs=FS)
    ax[2].plot(w, gd / FS * 1000, label=name)
ax[0].set(xlim=(0, 128), ylim=(-120, 5), xlabel="Hz", ylabel="dB", title="Module en aller-retour (|H|²)")
ax[0].axvline(60, ls="--", c="r", lw=0.8)
ax[1].set(xlim=(0, 60), xlabel="Hz", ylabel="rad", title="Phase (passage simple)")
ax[2].set(xlim=(0.5, 45), ylim=(0, 400), xlabel="Hz", ylabel="ms", title="Retard de groupe (passage simple)")
for a in ax: a.legend()
plt.tight_layout(); plt.savefig(FIG / "02_filter_responses.png", dpi=150); plt.show()

for name, sos in filters.items():
    f, mag, _ = frequency_response(sos)
    print(f"{name:7s} atténuation aller-retour à 60 Hz : {2 * mag[np.argmin(abs(f - 60))]:.1f} dB, "
          f"variation du gain 2–35 Hz : {np.ptp(2 * mag[(f > 2) & (f < 35)]):.2f} dB")

# %% [markdown]
# *Attention :* pour Chebyshev II, SciPy interprète les fréquences données comme les bords de la bande
# **atténuée** ; avec 0,5–40 Hz, la bande passante utile est donc nettement plus étroite, ce qui explique sa forte
# variation de gain entre 2 et 35 Hz. Il faudrait élargir ses fréquences pour une comparaison à bande passante égale.
#
# **Lecture.** Chebyshev I a la transition la plus raide mais ondule en bande passante, ce qui modifie
# les puissances de bande relatives ; Chebyshev II ondule en bande atténuée. Le retard de groupe d'un
# passage simple est non constant (distorsion de phase) pour les trois, d'où le filtrage aller-retour.
# **Choix : Butterworth d'ordre 4 en aller-retour**, sans ondulation dans les bandes EEG, avec une atténuation
# suffisante à 60 Hz pour les caractéristiques limitées à 40 Hz.
#
# **Justification des coupures.**
# - 0,5 Hz : supprime la dérive de ligne de base (sueur, mouvements d'électrodes) en gardant le delta.
# - 40 Hz : garde delta à gamma bas ; au-delà, l'EEG de scalp est dominé par l'EMG, principale source de faux positifs.
# - Notch 60 Hz (Q = 30) : réseau électrique de Boston (vérifié en notebook 01).

# %% [markdown]
# ## 2. Le filtrage modifie-t-il la crise ?

# %%
rec = parse_summary("chb01")["chb01_03.edf"]
x, fs, ch = load_record(rec)
y = preprocess(x, fs)
s, e = rec.seizures[0]
i0, i1 = int((s - 15) * fs), int((s + 25) * fs)
tt = np.arange(i0, i1) / fs
k = ch.index("T7-P7")
fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
ax[0].plot(tt, x[k, i0:i1], lw=0.6, c="gray", label="brut")
ax[0].plot(tt, y[k, i0:i1], lw=0.6, c="C0", label="filtré")
ax[0].axvline(s, c="r", ls="--"); ax[0].legend(); ax[0].set(ylabel="µV", title=f"{ch[k]} autour du début de crise")
f, Px = welch_psd(x[:, int(s * fs):int(e * fs)], fs, nperseg=512)
_, Py = welch_psd(y[:, int(s * fs):int(e * fs)], fs, nperseg=512)
ax2 = plt.axes([0.62, 0.12, 0.33, 0.3])
ax2.semilogy(f, Px.mean(0), c="gray", label="brut"); ax2.semilogy(f, Py.mean(0), c="C0", label="filtré")
ax2.set(xlim=(0, 100), title="DSP ictale moyenne", xlabel="Hz")
ax[1].axis("off")
plt.savefig(FIG / "02_before_after.png", dpi=150, bbox_inches="tight"); plt.show()

# %% [markdown]
# **Lecture.** La forme et l'instant d'apparition de la décharge rythmique sont conservés (phase nulle) ;
# seules la dérive lente et la composante au-delà de 40 Hz disparaissent. La DSP ictale est inchangée dans
# 1–35 Hz, bande qui porte l'essentiel de l'information de crise.

# %% [markdown]
# ## 3. Fenêtrage et étiquetage
#
# - fenêtres de 2 s (512 échantillons, Δf = 0,5 Hz), sans recouvrement pour le flux continu ;
# - fenêtres ictales supplémentaires décalées de 1 s (recouvrement 50 %) pour la classe minoritaire,
#   utilisées seulement à l'entraînement ;
# - étiquette 1 si la fenêtre est entièrement dans la crise, 0 si elle est hors crise, −1 si elle chevauche
#   une borne (exclue de l'entraînement) ; à l'entraînement, la classe 0 exclut aussi ±30 min autour des crises.

# %%
W, t = segment(y, fs, config.WINDOW_SEC, config.INTERICTAL_STEP_SEC)
lab = window_labels(t, config.WINDOW_SEC, rec.seizures)
print("fenêtres :", W.shape, "| classe 1 :", (lab == 1).sum(), "| bord :", (lab == -1).sum(),
      "| classe 0 :", (lab == 0).sum())
print(f"proportion ictale dans ce fichier : {(lab == 1).mean() * 100:.2f} %")

# %% [markdown]
# **Normalisation.** Aucune normalisation n'est appliquée au signal lui-même : l'amplitude absolue est une
# information utile (la crise augmente l'amplitude). Les caractéristiques sont standardisées dans le Pipeline,
# avec moyenne et écart-type estimés sur le seul jeu d'entraînement.
#
# ## Critères de validation
# - ondulation négligeable dans 1–35 Hz et forte atténuation au-delà de 40 Hz ;
# - aucun décalage temporel du début de crise ;
# - étiquetage cohérent avec les bornes du summary.
