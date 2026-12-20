"""Classification : construction des jeux, Pipelines, validation sans fuite.

Règles appliquées partout :
- le découpage train / test se fait par ENREGISTREMENT (intra-patient) ou par
  PATIENT (inter-patients), jamais par fenêtre ;
- imputation, normalisation, filtrage des corrélations, sélection et
  classifieur sont dans un Pipeline ajusté sur le train du pli ;
- le rééquilibrage (sous-échantillonnage de l'interictal) n'est appliqué
  qu'au train ; le test garde le ratio naturel et le flux continu ;
- les hyperparamètres sont choisis par validation croisée interne groupée
  (GroupKFold) sur le seul train.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from . import config
from .feature_selection import CorrelationFilter, build_selector

META = ["t_start", "extra", "label", "dist_to_seizure", "case", "patient", "record", "duration_sec"]


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #
def load_features(cases=None, columns=None) -> pd.DataFrame:
    """Concatène les fichiers parquet de data/features."""
    files = sorted(Path(config.DATA_FEATURES).glob("chb*/*.parquet"))
    if cases is not None:
        files = [f for f in files if f.parent.name in set(cases)]
    cols = None if columns is None else list(dict.fromkeys(META + list(columns)))
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def feature_columns(df: pd.DataFrame, families=None) -> list[str]:
    cols = [c for c in df.columns if c not in META]
    if families is not None:
        fam = {families} if isinstance(families, str) else set(families)
        cols = [c for c in cols if c.split("__")[0] in fam]
    return cols


def training_set(df: pd.DataFrame, ratio: float = 5.0, buffer_sec: float = config.BUFFER_SEC,
                 max_ictal: int | None = None, rng=None, mask=None, columns=None) -> pd.DataFrame:
    """Fenêtres d'entraînement : toutes les fenêtres ictales (y compris décalées
    de 1 s) et un sous-échantillon aléatoire d'interictal hors zone tampon,
    ``ratio`` fois plus nombreux. Le sous-échantillonnage est stratifié par
    patient pour qu'aucun patient ne domine la classe 0.

    ``mask`` restreint les lignes candidates (par exemple les patients
    d'entraînement) sans copier le DataFrame complet : la sélection se fait sur
    les indices, puis seules les lignes retenues sont copiées.
    """
    rng = np.random.default_rng(config.RANDOM_STATE if rng is None else rng)
    m = np.ones(len(df), dtype=bool) if mask is None else np.asarray(mask)
    label = df["label"].to_numpy()
    ict = np.flatnonzero(m & (label == 1))
    if max_ictal and len(ict) > max_ictal:
        ict = rng.choice(ict, max_ictal, replace=False)
    inter_mask = m & (label == 0) & ~df["extra"].to_numpy() & (df["dist_to_seizure"].to_numpy() > buffer_sec)
    inter = np.flatnonzero(inter_mask)
    patients = df["patient"].to_numpy()[inter]
    groups = np.unique(patients)
    per = max(1, int(ratio * len(ict)) // max(1, len(groups)))
    chosen = [rng.choice(inter[patients == g], min(per, int((patients == g).sum())), replace=False) for g in groups]
    idx = np.sort(np.concatenate([ict] + chosen))
    cols = slice(None) if columns is None else list(dict.fromkeys(META + list(columns)))
    return df.iloc[idx][cols] if columns is None else df.iloc[idx][cols].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Modèles
# --------------------------------------------------------------------------- #
def make_model(name: str, n_pos: int = 1, n_neg: int = 1):
    rs = config.RANDOM_STATE
    if name == "lr":
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    if name == "svm_linear":
        return LinearSVC(C=0.1, class_weight="balanced", max_iter=5000)
    if name == "svm_rbf":
        return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                   random_state=rs, cache_size=1000)
    if name == "svm_poly":
        return SVC(kernel="poly", degree=3, C=1.0, gamma="scale", class_weight="balanced",
                   random_state=rs, cache_size=1000)
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=rs)
    if name == "xgb":
        return XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.5, scale_pos_weight=n_neg / max(1, n_pos),
                             tree_method="hist", n_jobs=4, random_state=rs, eval_metric="logloss")
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1)
    raise ValueError(name)


PARAM_GRIDS = {
    "lr": {"clf__C": [0.01, 0.1, 1.0]},
    "svm_linear": {"clf__C": [0.01, 0.1, 1.0]},
    "svm_rbf": {"clf__C": [1.0, 10.0], "clf__gamma": ["scale", 0.003]},
    "svm_poly": {"clf__C": [0.1, 1.0]},
    "rf": {"clf__min_samples_leaf": [1, 5]},
    "xgb": {"clf__max_depth": [3, 6]},
    "knn": {"clf__n_neighbors": [5, 15, 31]},
}


def build_pipeline(model: str, selector: str | None = "anova", k: int = 100,
                   corr_threshold: float | None = 0.95, n_pos: int = 1, n_neg: int = 1) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median")),
             ("scale", StandardScaler())]
    if corr_threshold:
        steps.append(("corr", CorrelationFilter(corr_threshold)))
    steps.append(("select", build_selector(selector, k)))
    steps.append(("clf", make_model(model, n_pos, n_neg)))
    return Pipeline(steps)


def _safe_k(pipe: Pipeline, n_features: int):
    """Évite k > nombre de variables restant après le filtre de corrélation."""
    sel = pipe.named_steps["select"]
    if hasattr(sel, "k") and sel.k != "all":
        sel.k = min(sel.k, n_features)
    if hasattr(sel, "n_components") and sel.n_components:
        sel.n_components = min(sel.n_components, n_features)
    if hasattr(sel, "max_features") and sel.max_features:
        sel.max_features = min(sel.max_features, n_features)
    return pipe


def fit_model(train: pd.DataFrame, cols: list[str], model: str, selector="anova", k=100,
              tune: bool = False, group_col: str = "record", n_inner: int = 2):
    """Ajuste un Pipeline sur le train (avec recherche d'hyperparamètres groupée si ``tune``)."""
    X = train[cols].to_numpy(np.float32)
    y = train["label"].to_numpy()
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    pipe = _safe_k(build_pipeline(model, selector, k, n_pos=n_pos, n_neg=n_neg), len(cols))
    if tune:
        groups = train[group_col].to_numpy()
        n_splits = min(n_inner, len(np.unique(groups)))
        if n_splits >= 2:
            gs = GridSearchCV(pipe, PARAM_GRIDS[model], scoring="average_precision",
                              cv=GroupKFold(n_splits), n_jobs=1, refit=True, error_score=np.nan)
            gs.fit(X, y, groups=groups)
            return gs.best_estimator_, gs.best_params_
    pipe.fit(X, y)
    return pipe, {}


def scores(pipe, X: np.ndarray) -> np.ndarray:
    """Score de la classe 1 dans [0, 1].

    Modèles probabilistes : predict_proba. SVM : sigmoïde de la distance à
    l'hyperplan, 1 / (1 + exp(-d)) ; le seuil 0,5 correspond exactement à la
    frontière de décision d = 0. Ce score n'est pas une probabilité calibrée,
    mais il suffit pour la ROC (invariante par transformation monotone) et
    évite la validation croisée interne coûteuse de SVC(probability=True).
    """
    if hasattr(pipe, "predict_proba") and hasattr(pipe[-1], "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return 1.0 / (1.0 + np.exp(-pipe.decision_function(X)))


def predict_stream(pipe, test: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Probabilités sur le flux continu du test (fenêtres décalées exclues)."""
    t = test[~test.extra]
    out = t[["case", "patient", "record", "t_start", "label", "duration_sec"]].copy()
    out["proba"] = scores(pipe, t[cols].to_numpy(np.float32))
    return out


# --------------------------------------------------------------------------- #
# Schémas de validation
# --------------------------------------------------------------------------- #
def patient_specific_folds(df_patient: pd.DataFrame):
    """Leave-one-seizure-record-out : chaque enregistrement avec crise forme un
    pli de test ; les enregistrements sans crise sont répartis entre les plis
    (tour à tour) pour que toutes les heures soient testées une fois."""
    recs = df_patient.groupby("record")["label"].max()
    ictal_recs = sorted(recs[recs == 1].index)
    inter_recs = sorted(recs[recs < 1].index)
    folds = [[r] for r in ictal_recs]
    for i, r in enumerate(inter_recs):
        folds[i % len(folds)].append(r)
    for test_recs in folds:
        yield [r for r in recs.index if r not in test_recs], test_recs


def run_patient_specific(df: pd.DataFrame, cols, model, selector="anova", k=100, tune=False,
                         ratio=5.0, min_seizure_records: int = 3, verbose=True) -> pd.DataFrame:
    """Schéma A. Renvoie les prédictions concaténées (tous patients, tous plis)."""
    preds = []
    for patient, dp in df.groupby("patient"):
        n_ict_recs = dp.groupby("record")["label"].max().eq(1).sum()
        if n_ict_recs < min_seizure_records:
            continue
        t0 = time.time()
        for train_recs, test_recs in patient_specific_folds(dp):
            tr = training_set(dp[dp.record.isin(train_recs)], ratio=ratio)
            pipe, _ = fit_model(tr, cols, model, selector, k, tune=tune, group_col="record")
            p = predict_stream(pipe, dp[dp.record.isin(test_recs)], cols)
            p["fold"] = test_recs[0]
            preds.append(p)
        if verbose:
            print(f"  {patient}: {n_ict_recs} plis, {time.time() - t0:.0f} s", flush=True)
    return pd.concat(preds, ignore_index=True)


def run_cross_patient(df: pd.DataFrame, cols, model, selector="anova", k=100, tune=False,
                      ratio=3.0, max_ictal=None, verbose=True) -> pd.DataFrame:
    """Schéma B : leave-one-patient-out (chb01 et chb21 forment un seul patient)."""
    preds = []
    for patient in sorted(df.patient.unique()):
        t0 = time.time()
        is_test = (df["patient"] == patient).to_numpy()
        tr = training_set(df, ratio=ratio, max_ictal=max_ictal, mask=~is_test, columns=cols)
        pipe, _ = fit_model(tr, cols, model, selector, k, tune=tune, group_col="patient")
        p = predict_stream(pipe, df.loc[is_test, META + list(cols)], cols)
        del tr
        p["fold"] = patient
        preds.append(p)
        if verbose:
            print(f"  test {patient}: {time.time() - t0:.0f} s", flush=True)
    return pd.concat(preds, ignore_index=True)
