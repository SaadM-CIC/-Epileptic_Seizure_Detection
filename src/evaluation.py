"""Évaluation : métriques par fenêtre et métriques par événement.

On distingue :
- la classification de fenêtres (chaque fenêtre de 2 s est un exemple) ;
- la détection de crises réelles : les décisions sont lissées dans le temps
  pour produire des alarmes, comparées aux crises annotées.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from . import config


# --------------------------------------------------------------------------- #
# Niveau fenêtre
# --------------------------------------------------------------------------- #
def window_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    """Métriques sur les fenêtres étiquetées 0 ou 1 (les fenêtres de bord sont ignorées)."""
    m = y_true >= 0
    y, p = y_true[m], proba[m]
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "n_windows": int(m.sum()), "n_ictal": int(y.sum()),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "accuracy": (tp + tn) / max(1, len(y)),
        "precision": precision_score(y, yhat, zero_division=0),
        "sensitivity": recall_score(y, yhat, zero_division=0) if y.sum() else np.nan,
        "specificity": tn / max(1, tn + fp),
        "f1": f1_score(y, yhat, zero_division=0) if y.sum() else np.nan,
        "roc_auc": roc_auc_score(y, p) if both else np.nan,
        "pr_auc": average_precision_score(y, p) if both else np.nan,
    }


# --------------------------------------------------------------------------- #
# Du segment à l'événement
# --------------------------------------------------------------------------- #
def smooth_decisions(pred: np.ndarray, k: int = config.EVENT_K, n: int = config.EVENT_N) -> np.ndarray:
    """Décision lissée : 1 si au moins k des n dernières fenêtres sont positives (causal)."""
    c = np.convolve(pred.astype(int), np.ones(n, dtype=int), mode="full")[: len(pred)]
    return c >= k


def windows_to_events(t_start: np.ndarray, proba: np.ndarray, threshold: float = 0.5,
                      k: int = config.EVENT_K, n: int = config.EVENT_N,
                      win_sec: float = config.WINDOW_SEC,
                      merge_gap: float = config.MERGE_GAP_SEC) -> list[tuple[float, float]]:
    """Transforme les probabilités d'un enregistrement continu en alarmes.

    L'instant d'alarme est la FIN de la fenêtre qui déclenche (l'information
    n'est disponible qu'à ce moment) : la latence mesurée est donc réaliste
    pour un traitement en ligne, au filtrage non causal près.
    """
    order = np.argsort(t_start)
    t, p = t_start[order], proba[order]
    on = smooth_decisions(p >= threshold, k, n)
    events = []
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            events.append((t[i] + win_sec, t[j] + win_sec))
            i = j + 1
        else:
            i += 1
    merged = []
    for s, e in events:
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def event_metrics(alarms: list[tuple[float, float]], seizures: list[tuple[float, float]],
                  duration_sec: float, tol: float = config.ONSET_TOLERANCE_SEC) -> dict:
    """Comparaison alarmes / crises pour un enregistrement.

    - une crise est détectée si une alarme commence dans [début - tol, fin] ;
    - latence = début de la première telle alarme - début de crise ;
    - fausse alarme = alarme qui ne commence dans aucune crise (± tolérance).
    """
    detected, latencies = 0, []
    used = np.zeros(len(alarms), dtype=bool)
    for s, e in seizures:
        hits = [i for i, (a, _) in enumerate(alarms) if s - tol <= a <= e]
        if hits:
            detected += 1
            latencies.append(alarms[hits[0]][0] - s)
            used[hits] = True
    # une alarme commencée avant la crise et qui la recouvre est aussi une vraie détection
    for i, (a, b) in enumerate(alarms):
        if not used[i] and any(a < s and b >= s for s, _ in seizures):
            used[i] = True
    seizure_sec = sum(e - s for s, e in seizures)
    return {
        "n_seizures": len(seizures), "detected": detected,
        "latencies": latencies, "false_alarms": int((~used).sum()),
        "interictal_hours": (duration_sec - seizure_sec) / 3600,
    }


def summarize_events(per_record: list[dict]) -> dict:
    """Agrège les résultats événementiels de plusieurs enregistrements."""
    n = sum(r["n_seizures"] for r in per_record)
    d = sum(r["detected"] for r in per_record)
    fa = sum(r["false_alarms"] for r in per_record)
    h = sum(r["interictal_hours"] for r in per_record)
    lat = [x for r in per_record for x in r["latencies"]]
    return {
        "n_seizures": n, "detected": d,
        "event_sensitivity": d / n if n else np.nan,
        "false_alarms": fa, "hours": h, "fa_per_hour": fa / h if h else np.nan,
        "fa_per_24h": 24 * fa / h if h else np.nan,
        "median_latency_s": float(np.median(lat)) if lat else np.nan,
        "mean_latency_s": float(np.mean(lat)) if lat else np.nan,
    }


def evaluate_predictions(pred_df: pd.DataFrame, seizures_by_record: dict, threshold: float = 0.5,
                         k: int = config.EVENT_K, n: int = config.EVENT_N) -> tuple[dict, dict, list]:
    """pred_df : colonnes record, t_start, label, proba, duration_sec (flux continu).

    Renvoie (métriques fenêtre, métriques événement, détail par enregistrement).
    """
    wm = window_metrics(pred_df["label"].to_numpy(), pred_df["proba"].to_numpy(), threshold)
    per = []
    for rec, g in pred_df.groupby("record"):
        alarms = windows_to_events(g["t_start"].to_numpy(), g["proba"].to_numpy(), threshold, k, n)
        r = event_metrics(alarms, seizures_by_record.get(rec, []), float(g["duration_sec"].iloc[0]))
        r["record"] = rec
        r["alarms"] = alarms
        per.append(r)
    return wm, summarize_events(per), per
