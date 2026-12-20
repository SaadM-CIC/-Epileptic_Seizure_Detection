"""Analyse en ondelettes : DWT (Mallat), paquets d'ondelettes, CWT."""
from __future__ import annotations

import numpy as np
import pywt

from . import config


def dwt_decompose(x: np.ndarray, wavelet: str = config.WAVELET,
                  level: int = config.DWT_LEVEL):
    """Décomposition multiniveau [A_L, D_L, ..., D_1] le long du dernier axe."""
    return pywt.wavedec(x, wavelet, level=level, axis=-1, mode="symmetric")


def dwt_band_edges(fs: float = config.FS, level: int = config.DWT_LEVEL):
    """Bandes de fréquence nominales de chaque sous-bande (ordre de wavedec)."""
    edges = [("A%d" % level, (0.0, fs / 2 ** (level + 1)))]
    for j in range(level, 0, -1):
        edges.append(("D%d" % j, (fs / 2 ** (j + 1), fs / 2 ** j)))
    return edges


def subband_energy(coeffs) -> np.ndarray:
    """Énergie de chaque sous-bande : somme des carrés des coefficients. [..., n_bandes]"""
    return np.stack([np.sum(c ** 2, axis=-1) for c in coeffs], axis=-1)


def wavelet_entropy(energies: np.ndarray) -> np.ndarray:
    """Entropie de Shannon des énergies relatives des sous-bandes."""
    p = energies / (energies.sum(axis=-1, keepdims=True) + 1e-20)
    return -(p * np.log2(p + 1e-20)).sum(axis=-1)


def wpd_decompose(x: np.ndarray, wavelet: str = config.WAVELET, level: int = 4):
    """Paquets d'ondelettes : 2**level nœuds de largeur fs / 2**(level+1) Hz,
    renvoyés dans l'ordre fréquentiel. x : 1-D."""
    wp = pywt.WaveletPacket(x, wavelet, mode="symmetric", maxlevel=level)
    nodes = wp.get_level(level, order="freq")
    return [n.path for n in nodes], [n.data for n in nodes]


def cwt_scalogram(x: np.ndarray, fs: float = config.FS, fmin: float = 0.5,
                  fmax: float = 40.0, n_freqs: int = 80, wavelet: str = "cmor1.5-1.0"):
    """Scalogramme |W(a,b)|² avec une ondelette de Morlet complexe.

    Les échelles sont choisies pour couvrir [fmin, fmax] en espacement
    logarithmique. Renvoie (fréquences, puissance [n_freqs, N]).
    """
    freqs = np.geomspace(fmin, fmax, n_freqs)
    fc = pywt.central_frequency(wavelet)
    scales = fc * fs / freqs
    coef, f = pywt.cwt(x, scales, wavelet, sampling_period=1 / fs)
    return f, np.abs(coef) ** 2
