"""Tests unitaires : vérifient les briques mathématiques sur des signaux connus."""
import numpy as np
import pytest

from src import config
from src.data_loader import parse_summary
from src.evaluation import event_metrics, windows_to_events
from src.feature_extraction import _entropies_batch, approximate_entropy, hjorth_parameters, sample_entropy
from src.preprocessing import design_filter, apply_filter, segment, window_labels
from src.spectral_analysis import band_powers, dominant_frequency, welch_psd

FS = config.FS
t = np.arange(4 * FS) / FS


def test_alpha_sine_lands_in_alpha():
    x = np.sin(2 * np.pi * 10 * t)
    f, P = welch_psd(x, FS)
    bp = band_powers(f, P)
    assert max(bp, key=lambda k: bp[k] if k.startswith("rbp_") else -1) == "rbp_alpha"
    assert abs(dominant_frequency(f, P) - 10) <= 1


def test_bandpass_removes_drift_and_line_noise():
    x = np.sin(2 * np.pi * 10 * t) + 5 * np.sin(2 * np.pi * 0.1 * t) + np.sin(2 * np.pi * 60 * t)
    y = apply_filter(x, design_filter("butter"))
    f, P = welch_psd(y, FS)
    assert P[np.argmin(abs(f - 60))] < 1e-3 * P[np.argmin(abs(f - 10))]


def test_entropies_match_reference_and_order():
    rng = np.random.default_rng(0)
    noise, sine = rng.standard_normal(256), np.sin(np.arange(256) / 5)
    X = np.stack([noise, sine])
    ap, se = _entropies_batch(X)
    np.testing.assert_allclose(ap, approximate_entropy(X), rtol=1e-4)
    np.testing.assert_allclose(se, sample_entropy(X), rtol=1e-4)
    assert se[1] < se[0] and ap[1] < ap[0]  # un signal régulier est moins complexe
    antropy = pytest.importorskip("antropy")
    assert abs(se[0] - antropy.sample_entropy(noise, order=2)) < 1e-3


def test_hjorth_mobility_of_sine():
    f0 = 8.0
    x = np.sin(2 * np.pi * f0 * t)[None, None, :]
    h = hjorth_parameters(x)
    # mobilité ≈ 2π f0 / fs pour une sinusoïde (dérivée discrète)
    assert abs(h["mobility"][0, 0] - 2 * np.pi * f0 / FS) < 0.01
    assert abs(h["complexity"][0, 0] - 1) < 0.05


def test_window_labels():
    ts = np.arange(0, 20, 2.0)
    y = window_labels(ts, 2.0, [(4.0, 9.0)])
    assert list(y[:6]) == [0, 0, 1, 1, -1, 0]


def test_events_and_latency():
    ts = np.arange(0, 100, 2.0)
    p = ((ts >= 40) & (ts < 60)).astype(float)
    alarms = windows_to_events(ts, p, 0.5, 3, 3)
    assert len(alarms) == 1 and alarms[0][0] == 46.0  # fin de la 3e fenêtre positive
    em = event_metrics(alarms, [(40.0, 60.0)], 100.0)
    assert em["detected"] == 1 and em["false_alarms"] == 0 and em["latencies"] == [6.0]


def test_summary_chb01():
    s = parse_summary("chb01")
    assert sum(len(r.seizures) for r in s.values()) == 7
    assert s["chb01_03.edf"].seizures == [(2996.0, 3036.0)]


def test_brain_viz_scores_and_figure():
    from src import brain_viz, config
    rng = np.random.default_rng(0)
    fs = 256
    y = rng.normal(size=(18, fs * 60))
    y[:, fs * 30:fs * 40] *= 5  # « crise » : énergie ×25 pendant 10 s
    Z, t = brain_viz.activity_scores(y, fs)
    assert Z.shape == (len(t), 18)
    ins = (t > 31) & (t < 39)
    assert Z[ins].mean() > brain_viz.Z_ABNORMAL > Z[~ins & ((t < 28) | (t > 42))].mean()
    pos = brain_viz.channel_positions(config.CHANNELS)
    assert pos.shape == (18, 3)
    fig = brain_viz.brain_figure(Z[:5], t[:5], config.CHANNELS, y[0, :fs * 5], np.arange(fs * 5) / fs, "FP1-F7")
    assert len(fig.frames) == 5
