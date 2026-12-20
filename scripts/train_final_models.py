"""Entraîne les modèles utilisés par l'application Streamlit.

Pour chaque patient P, un modèle XGBoost sur caractéristiques hybrides est
entraîné SANS P (leave-one-patient-out) : l'application peut ainsi analyser un
enregistrement de P avec un modèle qui ne l'a jamais vu. Un modèle global
(tous patients) est aussi sauvegardé, à n'utiliser que sur de nouvelles données.

Usage : python -m scripts.train_final_models [modèle]
"""
import sys
import warnings

import joblib

from src import config
from src.classification import feature_columns, fit_model, load_features, training_set

warnings.filterwarnings("ignore")
HYBRID = ["time", "freq", "stft", "dwt", "nonlin", "hjorth"]

model = sys.argv[1] if len(sys.argv) > 1 else "xgb"
cols = feature_columns(load_features(["chb01"]).head(1), HYBRID)
df = load_features(columns=cols)
config.MODELS_DIR.mkdir(exist_ok=True)
for patient in sorted(df.patient.unique()) + ["all"]:
    mask = None if patient == "all" else (df["patient"] != patient).to_numpy()
    tr = training_set(df, ratio=3.0, max_ictal=8000, mask=mask, columns=cols)
    pipe, _ = fit_model(tr, cols, model, selector=None)
    name = f"{model}_hybrid_" + ("all" if patient == "all" else f"without_{patient}")
    joblib.dump({"pipeline": pipe, "columns": cols,
                 "info": {"model": model, "features": "hybrid (time, freq, stft, dwt, nonlin, hjorth)",
                          "excluded_patient": None if patient == "all" else patient,
                          "n_train_windows": len(tr), "n_train_ictal": int(tr.label.sum()),
                          "window_sec": config.WINDOW_SEC}},
                config.MODELS_DIR / f"{name}.joblib")
    print(name, len(tr), flush=True)
