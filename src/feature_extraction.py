"""Extraction des caractéristiques par fenêtre et par canal.

Familles (Phase 5 du cahier des charges) :
    A. temporelles   : mean, var, rms, kurtosis, skewness, zcr, line length
    B. fréquentielles: puissances de bande (Welch) absolues et relatives,
                       fréquence dominante, entropie spectrale, SEF90, puissance totale
    S. STFT          : moyenne et écart-type temporels des puissances de bande
                       calculées sur des sous-fenêtres de 0,5 s
    C. ondelettes    : log-énergies et énergies relatives DWT (db4, 5 niveaux),
                       entropie en ondelettes
    D. non linéaires : approximate entropy, sample entropy
    E. Hjorth        : activity, mobility, complexity

Chaque colonne est nommée ``<famille>__<caractéristique>__<canal>`` pour pouvoir
sélectionner une famille entière (expériences E1 à E5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .spectral_analysis import (band_power, dominant_frequency, spectral_edge_frequency,
                                spectral_entropy, stft_spectrogram, welch_psd)
from .wavelet_analysis import dwt_decompose, subband_energy, wavelet_entropy

FAMILIES = ["time", "freq", "stft", "dwt", "nonlin", "hjorth"]


# --------------------------------------------------------------------------- #
# A. Temporelles
# --------------------------------------------------------------------------- #
def time_features(W: np.ndarray) -> dict[str, np.ndarray]:
    """W : [K, C, L] -> dict de tableaux [K, C]."""
    mu = W.mean(-1)
    xc = W - mu[..., None]
    sign = np.signbit(xc)
    return {
        "mean": mu,
        "var": W.var(-1),
        "rms": np.sqrt((W ** 2).mean(-1)),
        "kurtosis": stats.kurtosis(W, axis=-1, fisher=False),
        "skewness": stats.skew(W, axis=-1),
        "zcr": (sign[..., 1:] != sign[..., :-1]).mean(-1),
        "line_length": np.abs(np.diff(W, axis=-1)).mean(-1),
    }


# --------------------------------------------------------------------------- #
# B. Fréquentielles (Welch)
# --------------------------------------------------------------------------- #
def freq_features(W: np.ndarray, fs: float = config.FS) -> dict[str, np.ndarray]:
    f, P = welch_psd(W, fs)
    out = {}
    total = band_power(f, P, (config.HIGHPASS_HZ, config.LOWPASS_HZ))
    out["log_total_power"] = np.log10(total + 1e-12)
    for name, b in config.BANDS.items():
        p = band_power(f, P, b)
        out[f"log_bp_{name}"] = np.log10(p + 1e-12)
        out[f"rbp_{name}"] = p / (total + 1e-12)
    out["dominant_freq"] = dominant_frequency(f, P)
    out["spectral_entropy"] = spectral_entropy(f, P)
    out["sef90"] = spectral_edge_frequency(f, P, 0.9)
    return out


def fft_features(W: np.ndarray, fs: float = config.FS) -> dict[str, np.ndarray]:
    """Variante FFT simple (périodogramme d'une seule fenêtre de Hann), pour
    comparer à Welch : mêmes descripteurs, estimateur plus variable."""
    from .spectral_analysis import periodogram_psd
    f, P = periodogram_psd(W, fs)
    out = {}
    total = band_power(f, P, (config.HIGHPASS_HZ, config.LOWPASS_HZ))
    out["log_total_power"] = np.log10(total + 1e-12)
    for name, b in config.BANDS.items():
        p = band_power(f, P, b)
        out[f"log_bp_{name}"] = np.log10(p + 1e-12)
        out[f"rbp_{name}"] = p / (total + 1e-12)
    out["dominant_freq"] = dominant_frequency(f, P)
    out["spectral_entropy"] = spectral_entropy(f, P)
    return out


# --------------------------------------------------------------------------- #
# S. STFT
# --------------------------------------------------------------------------- #
def stft_features(W: np.ndarray, fs: float = config.FS) -> dict[str, np.ndarray]:
    """Spectrogramme à sous-fenêtres de 0,5 s (pas 0,25 s) : décrit comment la
    puissance de bande évolue À L'INTÉRIEUR de la fenêtre de 2 s."""
    f, t, S = stft_spectrogram(W, fs, nperseg=int(fs / 2), noverlap=int(fs / 4))
    out = {}
    for name, b in config.BANDS.items():
        m = (f >= b[0]) & (f < b[1])
        if not m.any():  # delta 0,5-4 Hz : résolution 2 Hz -> bins 2 Hz
            m = (f >= max(b[0], f[1])) & (f < b[1])
        p = np.log10(S[..., m, :].sum(-2) + 1e-12)  # [K, C, T]
        out[f"mean_{name}"] = p.mean(-1)
        out[f"std_{name}"] = p.std(-1)
    return out


# --------------------------------------------------------------------------- #
# C. Ondelettes
# --------------------------------------------------------------------------- #
def dwt_features(W: np.ndarray, wavelet: str = config.WAVELET,
                 level: int = config.DWT_LEVEL) -> dict[str, np.ndarray]:
    coeffs = dwt_decompose(W, wavelet, level)
    E = subband_energy(coeffs)  # [K, C, level+1]  ordre A_L, D_L..D_1
    names = [f"A{level}"] + [f"D{j}" for j in range(level, 0, -1)]
    rel = E / (E.sum(-1, keepdims=True) + 1e-20)
    out = {}
    for i, n in enumerate(names):
        out[f"log_energy_{n}"] = np.log10(E[..., i] + 1e-12)
        out[f"rel_energy_{n}"] = rel[..., i]
        out[f"std_{n}"] = coeffs[i].std(-1)
    out["wavelet_entropy"] = wavelet_entropy(E)
    return out


# --------------------------------------------------------------------------- #
# D. Non linéaires
# --------------------------------------------------------------------------- #
def _embed(x: np.ndarray, m: int) -> np.ndarray:
    """Vecteurs d'embedding [..., N-m+1, m] (fenêtres glissantes de longueur m)."""
    return np.lib.stride_tricks.sliding_window_view(x, m, axis=-1)


def _match_counts(x: np.ndarray, m: int, r: np.ndarray, self_match: bool):
    """Pour chaque vecteur de longueur m, nombre de vecteurs à distance de
    Chebyshev <= r. x : [C, N], r : [C]. Renvoie [C, N-m+1]."""
    E = _embed(x, m)                                   # [C, n, m]
    D = np.abs(E[:, :, None, :] - E[:, None, :, :]).max(-1)  # [C, n, n]
    M = D <= r[:, None, None]
    cnt = M.sum(-1)
    return cnt if self_match else cnt - 1


def approximate_entropy(x: np.ndarray, m: int = 2, r_factor: float = 0.2) -> np.ndarray:
    """ApEn(m, r) = Phi_m(r) - Phi_{m+1}(r), Phi_m = moyenne de ln C_i^m(r).

    Les auto-correspondances sont comptées (définition de Pincus), ce qui
    biaise ApEn vers des valeurs faibles sur des séries courtes. x : [C, N].
    """
    r = r_factor * x.std(-1)
    N = x.shape[-1]
    phi = []
    for mm in (m, m + 1):
        c = _match_counts(x, mm, r, self_match=True) / (N - mm + 1)
        phi.append(np.log(c).mean(-1))
    return phi[0] - phi[1]


def sample_entropy(x: np.ndarray, m: int = 2, r_factor: float = 0.2) -> np.ndarray:
    """SampEn(m, r) = -ln(A / B) : B = paires similaires de longueur m,
    A = paires restant similaires à m + 1 ; auto-correspondances exclues
    (Richman et Moorman, 2000). Les N - m premiers vecteurs sont utilisés
    pour les deux longueurs, afin que A et B portent sur les mêmes vecteurs."""
    r = r_factor * x.std(-1)
    N = x.shape[-1]
    B = _match_counts(x[:, : N - 1], m, r, self_match=False).sum(-1)
    A = _match_counts(x, m + 1, r, self_match=False).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = -np.log(A / B)
    se[~np.isfinite(se)] = np.nan
    return se


def _entropies_batch(X: np.ndarray, m: int = 2, r_factor: float = 0.2):
    """ApEn et SampEn vectorisés sur un lot X [B, N] (même résultat que les
    fonctions ci-dessus, vérifié contre antropy).

    Astuce : la matrice |x_i - x_j| est calculée une seule fois ; la distance de
    Chebyshev entre vecteurs de longueur m s'obtient par le maximum de ses
    diagonales décalées : D_m(i, j) = max_{k<m} |x_{i+k} - x_{j+k}|.
    """
    X = X.astype(np.float32)
    B, N = X.shape
    r = (r_factor * X.std(-1))[:, None, None]
    A0 = np.abs(X[:, :, None] - X[:, None, :])          # [B, N, N]
    D2 = np.maximum(A0[:, :-1, :-1], A0[:, 1:, 1:])    # m = 2 : [B, N-1, N-1]
    D3 = np.maximum(D2[:, :-1, :-1], A0[:, 2:, 2:])    # m = 3 : [B, N-2, N-2]
    M2, M3 = D2 <= r, D3 <= r
    c2, c3 = M2.sum(-1), M3.sum(-1)                    # auto-correspondances incluses
    apen = np.log(c2 / (N - 1)).mean(-1) - np.log(c3 / (N - 2)).mean(-1)
    Bm = M2[:, :-1, :-1].sum((-1, -2)) - (N - 2)       # N-m vecteurs, sans diagonale
    Am = c3.sum(-1) - (N - 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        sampen = -np.log(Am / Bm)
    sampen[~np.isfinite(sampen)] = np.nan
    return apen, sampen


def nonlinear_features(W: np.ndarray, decim: int = 2, batch: int = 64) -> dict[str, np.ndarray]:
    """ApEn et SampEn (m = 2, r = 0,2 sigma), canal par canal.

    Pour limiter le coût O(N²), le signal (déjà filtré passe-bas à 40 Hz) est
    décimé d'un facteur 2 : 128 Hz, Nyquist 64 Hz > 40 Hz, donc pas de repliement.
    """
    K, C, _ = W.shape
    X = np.ascontiguousarray(W[..., ::decim]).reshape(K * C, -1)
    ap = np.empty(K * C)
    se = np.empty(K * C)
    for i in range(0, K * C, batch):
        ap[i:i + batch], se[i:i + batch] = _entropies_batch(X[i:i + batch])
    return {"apen": ap.reshape(K, C), "sampen": se.reshape(K, C)}


# --------------------------------------------------------------------------- #
# E. Hjorth
# --------------------------------------------------------------------------- #
def hjorth_parameters(W: np.ndarray) -> dict[str, np.ndarray]:
    d1 = np.diff(W, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = W.var(-1), d1.var(-1), d2.var(-1)
    mob = np.sqrt(v1 / (v0 + 1e-20))
    comp = np.sqrt(v2 / (v1 + 1e-20)) / (mob + 1e-20)
    return {"activity": v0, "mobility": mob, "complexity": comp}


# --------------------------------------------------------------------------- #
# Assemblage
# --------------------------------------------------------------------------- #
_EXTRACTORS = {
    "time": time_features,
    "freq": freq_features,
    "stft": stft_features,
    "dwt": dwt_features,
    "nonlin": nonlinear_features,
    "hjorth": hjorth_parameters,
    "fft": fft_features,
}


def extract_all(W: np.ndarray, channels=config.CHANNELS,
                families=("time", "freq", "stft", "dwt", "nonlin", "hjorth", "fft")) -> pd.DataFrame:
    """W [K, C, L] -> DataFrame [K, n_caractéristiques]."""
    cols = {}
    for fam in families:
        for name, arr in _EXTRACTORS[fam](W).items():
            for c, ch in enumerate(channels):
                cols[f"{fam}__{name}__{ch}"] = arr[:, c].astype(np.float32)
    return pd.DataFrame(cols)


def family_columns(columns, families) -> list[str]:
    families = set([families] if isinstance(families, str) else families)
    return [c for c in columns if c.split("__")[0] in families]
