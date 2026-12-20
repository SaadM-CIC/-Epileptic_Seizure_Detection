"""Sélection de variables, compatible ``sklearn.pipeline.Pipeline``.

Toutes les méthodes sont des transformeurs ajustés dans ``fit`` : placées dans
un Pipeline, elles ne voient que les données d'entraînement de chaque pli,
ce qui empêche toute fuite vers le test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif, mutual_info_classif

from . import config


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Supprime les variables redondantes : parmi deux variables de corrélation
    |rho| > ``threshold`` (Pearson, calculée sur le train), garde la première."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        sd = X.std(0)
        ok = sd > 0
        C = np.zeros((X.shape[1], X.shape[1]))
        Xs = (X[:, ok] - X[:, ok].mean(0)) / sd[ok]
        C[np.ix_(ok, ok)] = np.abs(Xs.T @ Xs) / len(X)
        keep = np.zeros(X.shape[1], dtype=bool)
        for j in np.where(ok)[0]:
            if not np.any(C[j, keep] > self.threshold):
                keep[j] = True
        self.support_ = keep
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_]

    def get_support(self):
        return self.support_


def build_selector(method: str | None, k: int = 100):
    """Fabrique l'étape de sélection.

    - None       : aucune sélection
    - 'anova'    : k meilleures variables au test F (ANOVA à un facteur)
    - 'mi'       : k meilleures selon l'information mutuelle
    - 'trees'    : importance d'un Extra-Trees (k variables)
    - 'pca'      : projection sur k composantes principales (pas une sélection :
                   les composantes mélangent toutes les variables)
    """
    if method in (None, "none"):
        return "passthrough"
    if method == "anova":
        return SelectKBest(f_classif, k=k)
    if method == "mi":
        return SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=config.RANDOM_STATE), k=k)
    if method == "trees":
        est = ExtraTreesClassifier(200, class_weight="balanced", n_jobs=-1,
                                   random_state=config.RANDOM_STATE)
        return SelectFromModel(est, max_features=k, threshold=-np.inf)
    if method == "pca":
        return PCA(n_components=k, random_state=config.RANDOM_STATE)
    raise ValueError(method)


def correlation_table(df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """Paires de variables fortement corrélées (analyse exploratoire, Phase 5)."""
    C = df.corr().abs()
    iu = np.triu_indices_from(C, 1)
    pairs = pd.DataFrame({"a": C.index[iu[0]], "b": C.columns[iu[1]], "rho": C.values[iu]})
    return pairs[pairs.rho > threshold].sort_values("rho", ascending=False)


def fisher_score(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Score de Fisher par variable : (mu1 - mu0)² / (s1² + s0²)."""
    a, b = X[y == 1], X[y == 0]
    return (a.mean(0) - b.mean(0)) ** 2 / (a.var(0) + b.var(0) + 1e-12)
