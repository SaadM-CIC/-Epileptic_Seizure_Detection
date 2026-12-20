"""Prétraitement : filtrage numérique, fenêtrage, étiquetage, normalisation.

Filtres IIR conçus en sections du second ordre (SOS), plus stables
numériquement que la forme (b, a) pour les ordres élevés et les fréquences de
coupure basses (0,5 Hz à 256 Hz donne un pôle très proche du cercle unité).
Application en aller-retour (``sosfiltfilt``) : phase nulle, donc pas de
décalage du début de crise, au prix d'un traitement non causal (hors ligne).
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import config


# --------------------------------------------------------------------------- #
# Conception des filtres
# --------------------------------------------------------------------------- #
def design_filter(kind: str = "butter", btype: str = "bandpass",
                  cutoff=(config.HIGHPASS_HZ, config.LOWPASS_HZ),
                  order: int = config.FILTER_ORDER, fs: float = config.FS,
                  rp: float = 0.5, rs: float = 40.0) -> np.ndarray:
    """Renvoie les coefficients SOS d'un filtre IIR.

    kind : 'butter' (réponse maximalement plate), 'cheby1' (ondulation ``rp`` dB
    en bande passante, transition plus raide) ou 'cheby2' (ondulation ``rs`` dB
    en bande atténuée).
    """
    if kind == "butter":
        return signal.butter(order, cutoff, btype=btype, fs=fs, output="sos")
    if kind == "cheby1":
        return signal.cheby1(order, rp, cutoff, btype=btype, fs=fs, output="sos")
    if kind == "cheby2":
        return signal.cheby2(order, rs, cutoff, btype=btype, fs=fs, output="sos")
    raise ValueError(kind)


def frequency_response(sos: np.ndarray, fs: float = config.FS, n: int = 4096):
    """(f, |H(f)| en dB, phase en rad) pour comparer les filtres."""
    f, h = signal.sosfreqz(sos, worN=n, fs=fs)
    return f, 20 * np.log10(np.maximum(np.abs(h), 1e-12)), np.unwrap(np.angle(h))


def apply_filter(x: np.ndarray, sos: np.ndarray, zero_phase: bool = True) -> np.ndarray:
    """Filtre le long du dernier axe (temps)."""
    return signal.sosfiltfilt(sos, x, axis=-1) if zero_phase else signal.sosfilt(sos, x, axis=-1)


def notch(x: np.ndarray, f0: float = config.NOTCH_HZ, q: float = 30.0,
          fs: float = config.FS) -> np.ndarray:
    """Filtre coupe-bande IIR du 2e ordre centré sur f0 (largeur f0/Q)."""
    b, a = signal.iirnotch(f0, q, fs=fs)
    return signal.filtfilt(b, a, x, axis=-1)


def preprocess(x: np.ndarray, fs: float = config.FS, kind: str = "butter") -> np.ndarray:
    """Chaîne standard : passe-bande 0,5-40 Hz puis notch 60 Hz."""
    sos = design_filter(kind, "bandpass", (config.HIGHPASS_HZ, config.LOWPASS_HZ), fs=fs)
    y = apply_filter(x, sos)
    if config.NOTCH_HZ < fs / 2:
        y = notch(y, config.NOTCH_HZ, fs=fs)
    return y


# --------------------------------------------------------------------------- #
# Fenêtrage et étiquetage
# --------------------------------------------------------------------------- #
def segment(x: np.ndarray, fs: float, win_sec: float, step_sec: float,
            start: float = 0.0, stop: float | None = None):
    """Découpe x [C, N] en fenêtres [K, C, L]. Renvoie aussi les instants de début (s)."""
    L, H = int(round(win_sec * fs)), int(round(step_sec * fs))
    n0 = int(start * fs)
    n1 = x.shape[-1] if stop is None else min(int(stop * fs), x.shape[-1])
    starts = np.arange(n0, n1 - L + 1, H)
    if len(starts) == 0:
        return np.empty((0, x.shape[0], L), dtype=x.dtype), np.empty(0)
    idx = starts[:, None] + np.arange(L)[None, :]
    return np.transpose(x[:, idx], (1, 0, 2)), starts / fs


def window_labels(t_start: np.ndarray, win_sec: float, seizures, buffer_sec: float = 0.0):
    """Étiquette de chaque fenêtre.

    1  : fenêtre entièrement dans une crise ;
    0  : fenêtre à plus de ``buffer_sec`` de toute crise ;
    -1 : fenêtre de bord ou dans la zone tampon (exclue de l'entraînement,
         gardée pour l'évaluation continue).
    """
    t_end = t_start + win_sec
    y = np.zeros(len(t_start), dtype=int)
    for s, e in seizures:
        inside = (t_start >= s) & (t_end <= e)
        near = (t_end > s - buffer_sec) & (t_start < e + buffer_sec)
        y[near & (y != 1)] = -1
        y[inside] = 1
    return y


def windows_for_record(x: np.ndarray, fs: float, seizures,
                       win_sec: float = config.WINDOW_SEC,
                       step_sec: float = config.INTERICTAL_STEP_SEC):
    """Flux continu de fenêtres d'un enregistrement (pour l'évaluation)."""
    W, t = segment(x, fs, win_sec, step_sec)
    return W, t, window_labels(t, win_sec, seizures, buffer_sec=0.0)


def zscore(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """Normalisation par fenêtre (moyenne nulle, variance unité).

    Utile pour visualiser ; pour la classification, la normalisation des
    caractéristiques se fait dans le Pipeline, sur le seul jeu d'entraînement.
    """
    return (x - x.mean(axis=axis, keepdims=True)) / (x.std(axis=axis, keepdims=True) + eps)
