"""Paramètres centraux du projet.

Toutes les constantes partagées par les modules, les notebooks et l'application
sont définies ici, pour que chaque expérience soit reproductible et que chaque
choix méthodologique soit visible à un seul endroit.
"""
from pathlib import Path

# --------------------------------------------------------------------------- #
# Chemins
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_FEATURES = ROOT / "data" / "features"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "results" / "figures"
METRICS_DIR = ROOT / "results" / "metrics"

PHYSIONET_URL = "https://physionet-open.s3.amazonaws.com/chbmit/1.0.0"

# --------------------------------------------------------------------------- #
# Signal
# --------------------------------------------------------------------------- #
FS = 256  # Hz, fréquence d'échantillonnage de CHB-MIT (vérifiée dans les 24 summary)

# Sous-ensemble commun de 18 canaux bipolaires (double banane + ligne médiane).
# Exclus : T8-P8 dupliqué, P7-T7 (= -T7-P7), T7-FT9, FT9-FT10, FT10-T8 (absents
# de certains montages).
CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]

# --------------------------------------------------------------------------- #
# Prétraitement (justifié en Phase 3)
# --------------------------------------------------------------------------- #
HIGHPASS_HZ = 0.5     # supprime la dérive de ligne de base, garde le delta
LOWPASS_HZ = 40.0     # garde delta -> gamma bas, coupe l'essentiel de l'EMG
NOTCH_HZ = 60.0       # réseau électrique américain (Boston), pas 50 Hz
FILTER_ORDER = 4      # ordre Butterworth (appliqué en aller-retour -> ordre effectif 8)

# --------------------------------------------------------------------------- #
# Fenêtrage et étiquetage
# --------------------------------------------------------------------------- #
WINDOW_SEC = 2.0           # 512 échantillons -> résolution 0,5 Hz
ICTAL_STEP_SEC = 1.0       # recouvrement 50 % pour la classe minoritaire
INTERICTAL_STEP_SEC = 2.0  # sans recouvrement
BUFFER_SEC = 30 * 60       # zone tampon autour des crises exclue de la classe 0 à l'entraînement

# --------------------------------------------------------------------------- #
# Bandes EEG (Hz)
# --------------------------------------------------------------------------- #
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}

# --------------------------------------------------------------------------- #
# Ondelettes
# --------------------------------------------------------------------------- #
WAVELET = "db4"
DWT_LEVEL = 5

# --------------------------------------------------------------------------- #
# Détection événementielle
# --------------------------------------------------------------------------- #
EVENT_K = 3            # nombre de fenêtres positives requises ...
EVENT_N = 3            # ... parmi les N dernières (3 x 2 s = 6 s)
MERGE_GAP_SEC = 30.0   # deux alarmes séparées de moins de 30 s = un seul événement
ONSET_TOLERANCE_SEC = 10.0  # une alarme jusqu'à 10 s avant le début compte comme détection

RANDOM_STATE = 42

# Groupes de patients : chb21 est le même sujet que chb01 (PhysioNet).
PATIENT_OF_CASE = {f"chb{i:02d}": f"chb{i:02d}" for i in range(1, 25)}
PATIENT_OF_CASE["chb21"] = "chb01"
