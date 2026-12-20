"""Exécute le plan d'expériences (Phase 6 et 7) sur les caractéristiques extraites.

Usage : python -m scripts.run_experiments [A|B|all] [nom_experience,...]

Chaque expérience produit :
  results/metrics/preds/<schéma>_<exp>.parquet   prédictions sur le flux continu
  results/metrics/per_patient_<schéma>.csv       métriques par patient (ajoutées)
  results/metrics/summary_<schéma>.csv           moyenne et écart-type sur les patients
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

from src import config
from src.classification import feature_columns, load_features, run_cross_patient, run_patient_specific
from src.data_loader import get_seizure_intervals
from src.evaluation import evaluate_predictions

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

HYBRID = ["time", "freq", "stft", "dwt", "nonlin", "hjorth"]

# nom : (familles, modèle, sélection, k, réglage des hyperparamètres)
EXPERIMENTS = {
    # E1 à E5 : apport de chaque représentation (cahier des charges, Phase 6)
    "E1a_FFT_SVM": (["fft"], "svm_rbf", "anova", 100, False),
    "E1b_Welch_SVM": (["freq"], "svm_rbf", "anova", 100, False),
    "E2_STFT_SVM": (["stft"], "svm_rbf", "anova", 100, False),
    "E3_DWT_SVM": (["dwt"], "svm_rbf", "anova", 100, False),
    "E4_DWT_RF": (["dwt"], "rf", None, 100, False),
    "E5_Hybrid_XGB": (HYBRID, "xgb", None, 100, False),
    # familles restantes seules (ablation)
    "F_Time_SVM": (["time"], "svm_rbf", "anova", 100, False),
    "F_Nonlin_SVM": (["nonlin"], "svm_rbf", None, 100, False),
    "F_Hjorth_SVM": (["hjorth"], "svm_rbf", None, 100, False),
    # E6 : comparaison des classifieurs sur le jeu hybride, hyperparamètres réglés
    "M_LR": (HYBRID, "lr", "anova", 100, True),
    "M_SVM_linear": (HYBRID, "svm_linear", "anova", 100, True),
    "M_SVM_rbf": (HYBRID, "svm_rbf", "anova", 100, True),
    "M_SVM_poly": (HYBRID, "svm_poly", "anova", 100, True),
    "M_RF": (HYBRID, "rf", None, 100, True),
    "M_XGB": (HYBRID, "xgb", None, 100, True),
    "M_KNN": (HYBRID, "knn", "anova", 50, True),
    # sélection de variables (SVM RBF, jeu hybride)
    "S_none": (HYBRID, "svm_rbf", None, 100, False),
    "S_anova": (HYBRID, "svm_rbf", "anova", 100, False),
    "S_mi": (HYBRID, "svm_rbf", "mi", 100, False),
    "S_trees": (HYBRID, "svm_rbf", "trees", 100, False),
    "S_pca": (HYBRID, "svm_rbf", "pca", 30, False),
}

# Le schéma inter-patients est plus coûteux (23 plis, ~12 000 fenêtres d'entraînement
# chacun) : pas de recherche interne pour les SVM à noyau, le KNN et la forêt
# aléatoire (hyperparamètres par défaut de make_model), recherche conservée pour
# LR, SVM linéaire et XGBoost. Les fenêtres ictales d'entraînement sont plafonnées
# à 3 000 (tirage aléatoire) et l'interictal à 3 fois ce nombre.
CROSS_NO_TUNE = {"M_SVM_rbf", "M_SVM_poly", "M_KNN", "M_RF"}
CROSS_MAX_ICTAL = 3000


def seizures_all(cases):
    out = {}
    for c in cases:
        out.update(get_seizure_intervals(c))
    return out


def metrics_by_patient(pred, sz):
    rows = []
    for patient, g in pred.groupby("patient"):
        wm, em, _ = evaluate_predictions(g, sz)
        rows.append({"patient": patient, **wm, **em})
    return pd.DataFrame(rows)


def run(scheme, names, df, sz):
    out_dir = config.METRICS_DIR / "preds"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_path = config.METRICS_DIR / f"per_patient_{scheme}.csv"
    for name in names:
        fams, model, sel, k, tune = EXPERIMENTS[name]
        pred_path = out_dir / f"{scheme}_{name}.parquet"
        if pred_path.exists():
            print(f"[{scheme}] {name} déjà fait", flush=True)
            continue
        cols = feature_columns(df, fams)
        print(f"[{scheme}] {name}: {len(cols)} variables, modèle {model}, sélection {sel}", flush=True)
        t0 = time.time()
        if scheme == "A":
            pred = run_patient_specific(df, cols, model, sel, k, tune=tune, verbose=False)
        else:
            pred = run_cross_patient(df, cols, model, sel, k, tune=tune and name not in CROSS_NO_TUNE,
                                     ratio=3.0, max_ictal=CROSS_MAX_ICTAL, verbose=False)
        elapsed = time.time() - t0
        pred.to_parquet(pred_path)
        mp = metrics_by_patient(pred, sz)
        mp.insert(0, "experiment", name)
        mp["seconds"] = elapsed
        mp.to_csv(per_path, mode="a", header=not per_path.exists(), index=False)
        s = mp[["sensitivity", "specificity", "f1", "roc_auc", "event_sensitivity", "fa_per_24h",
                "median_latency_s"]].mean()
        print(f"    {elapsed:.0f} s | " + ", ".join(f"{k}={v:.3f}" for k, v in s.items()), flush=True)
    summarize(scheme)


def summarize(scheme):
    per_path = config.METRICS_DIR / f"per_patient_{scheme}.csv"
    if not per_path.exists():
        return
    mp = pd.read_csv(per_path)
    cols = ["accuracy", "precision", "sensitivity", "specificity", "f1", "roc_auc", "pr_auc",
            "event_sensitivity", "fa_per_24h", "median_latency_s"]
    g = mp.groupby("experiment")
    summ = g[cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    pooled = g[["n_seizures", "detected", "false_alarms", "hours"]].sum()
    pooled["pooled_event_sensitivity"] = pooled.detected / pooled.n_seizures
    pooled["pooled_fa_per_24h"] = 24 * pooled.false_alarms / pooled.hours
    summ = summ.join(pooled).join(g["patient"].count().rename("n_patients")).join(g["seconds"].first())
    summ.to_csv(config.METRICS_DIR / f"summary_{scheme}.csv")


if __name__ == "__main__":
    scheme = sys.argv[1] if len(sys.argv) > 1 else "all"
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(EXPERIMENTS)
    df = load_features()
    cases = sorted(df.case.unique())
    sz = seizures_all(cases)
    print(f"{len(df)} fenêtres, {df.patient.nunique()} patients, {df.record.nunique()} enregistrements", flush=True)
    for sc in (["A", "B"] if scheme == "all" else [scheme]):
        run(sc, names, df, sz)
