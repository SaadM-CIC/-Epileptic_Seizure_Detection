"""Analyse spectrale : FFT, périodogramme, Welch, STFT, puissances de bande."""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import config


def fft_spectrum(x: np.ndarray, fs: float = config.FS, window: str = "hann"):
    """Spectre d'amplitude unilatéral |X(f)| d'une fenêtre (dernier axe)."""
    n = x.shape[-1]
    w = signal.get_window(window, n)
    X = np.fft.rfft(x * w, axis=-1)
    f = np.fft.rfftfreq(n, 1 / fs)
    return f, np.abs(X) * 2 / w.sum()


def periodogram_psd(x: np.ndarray, fs: float = config.FS, window: str = "hann"):
    """Périodogramme modifié (une seule fenêtre) : estimateur non consistant."""
    return signal.periodogram(x, fs=fs, window=window, axis=-1, scaling="density")


def welch_psd(x: np.ndarray, fs: float = config.FS, nperseg: int | None = None,
              noverlap: int | None = None):
    """DSP de Welch : moyenne de périodogrammes de sous-segments recouvrants.

    Par défaut nperseg = 1 s (256 échantillons, résolution 1 Hz) et 50 % de
    recouvrement, soit 3 segments sur une fenêtre de 2 s.
    """
    nperseg = nperseg or int(fs)
    nperseg = min(nperseg, x.shape[-1])
    return signal.welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap, axis=-1)


def stft_spectrogram(x: np.ndarray, fs: float = config.FS, nperseg: int = 256,
                     noverlap: int = 192):
    """Spectrogramme |STFT|² : (f, t, Sxx[..., f, t])."""
    return signal.spectrogram(x, fs=fs, nperseg=nperseg, noverlap=noverlap,
                              axis=-1, scaling="density", mode="psd")


def band_power(f: np.ndarray, psd: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """Puissance absolue dans [f1, f2) par intégration trapézoïdale de la DSP."""
    m = (f >= band[0]) & (f < band[1])
    return np.trapezoid(psd[..., m], f[m], axis=-1)


def band_powers(f: np.ndarray, psd: np.ndarray, bands=config.BANDS,
                relative: bool = True) -> dict[str, np.ndarray]:
    """Puissances (absolues et relatives) dans chaque bande EEG."""
    total = band_power(f, psd, (bands["delta"][0], max(b[1] for b in bands.values())))
    out = {}
    for name, b in bands.items():
        p = band_power(f, psd, b)
        out[f"bp_{name}"] = p
        if relative:
            out[f"rbp_{name}"] = p / (total + 1e-12)
    return out


def dominant_frequency(f: np.ndarray, psd: np.ndarray,
                       fmin: float = config.HIGHPASS_HZ, fmax: float = config.LOWPASS_HZ):
    m = (f >= fmin) & (f <= fmax)
    return f[m][np.argmax(psd[..., m], axis=-1)]


def spectral_entropy(f: np.ndarray, psd: np.ndarray,
                     fmin: float = config.HIGHPASS_HZ, fmax: float = config.LOWPASS_HZ,
                     normalize: bool = True):
    """Entropie de Shannon de la DSP normalisée en distribution de probabilité."""
    m = (f >= fmin) & (f <= fmax)
    p = psd[..., m]
    p = p / (p.sum(axis=-1, keepdims=True) + 1e-20)
    h = -(p * np.log2(p + 1e-20)).sum(axis=-1)
    return h / np.log2(m.sum()) if normalize else h


def spectral_edge_frequency(f: np.ndarray, psd: np.ndarray, q: float = 0.9,
                            fmax: float = config.LOWPASS_HZ):
    """Fréquence sous laquelle se trouve q % de la puissance (0-fmax)."""
    m = f <= fmax
    c = np.cumsum(psd[..., m], axis=-1)
    c = c / (c[..., -1:] + 1e-20)
    return f[m][np.argmax(c >= q, axis=-1)]
