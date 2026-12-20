"""Extrait les caractéristiques de tous les EDF téléchargés.

Pour chaque enregistrement :
  1. lecture des 18 canaux communs, filtrage 0,5-40 Hz + notch 60 Hz ;
  2. flux continu de fenêtres de 2 s sans recouvrement (évaluation + classe 0) ;
  3. fenêtres ictales supplémentaires décalées de 1 s (recouvrement 50 %,
     marquées extra=True, utilisées seulement à l'entraînement) ;
  4. sauvegarde dans data/features/<cas>/<fichier>.parquet.

Usage : python -m scripts.build_features [n_processus]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd

from src import config
from src.data_loader import load_record, select_records
from src.feature_extraction import extract_all
from src.preprocessing import preprocess, segment, window_labels


def dist_to_seizure(t, win, seizures):
    """Distance (s) entre chaque fenêtre et la crise la plus proche du fichier."""
    if not seizures:
        return np.full(len(t), np.inf)
    d = np.full(len(t), np.inf)
    for s, e in seizures:
        di = np.maximum(0, np.maximum(s - (t + win), t - e))
        d = np.minimum(d, di)
    return d


def features_in_chunks(W, chunk=600):
    return pd.concat([extract_all(W[i:i + chunk]) for i in range(0, len(W), chunk)],
                     ignore_index=True)


def process(rec):
    out = config.DATA_FEATURES / rec.case / rec.name.replace(".edf", ".parquet")
    if out.exists():
        return rec.name, "déjà fait"
    if not rec.path.exists():
        return rec.name, "EDF absent"
    try:
        t0 = time.time()
        x, fs, ch = load_record(rec)
        x = preprocess(x, fs).astype(np.float32)
        win = config.WINDOW_SEC
        W, t = segment(x, fs, win, config.INTERICTAL_STEP_SEC)
        meta = pd.DataFrame({"t_start": t, "extra": False})
        parts = [(W, meta)]
        for s, e in rec.seizures:  # fenêtres ictales décalées de 1 s
            We, te = segment(x, fs, win, config.ICTAL_STEP_SEC, start=s, stop=e)
            keep = (np.round(te - s) % 2 == 1)
            if keep.any():
                parts.append((We[keep], pd.DataFrame({"t_start": te[keep], "extra": True})))
        dfs = []
        for Wp, mp in parts:
            f = features_in_chunks(Wp)
            dfs.append(pd.concat([mp.reset_index(drop=True), f], axis=1))
        df = pd.concat(dfs, ignore_index=True)
        df["label"] = window_labels(df["t_start"].to_numpy(), win, rec.seizures, 0.0)
        df["dist_to_seizure"] = dist_to_seizure(df["t_start"].to_numpy(), win, rec.seizures)
        df["case"] = rec.case
        df["patient"] = config.PATIENT_OF_CASE[rec.case]
        df["record"] = rec.name
        df["duration_sec"] = x.shape[1] / fs
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out)
        return rec.name, f"{len(df)} fenêtres, {time.time() - t0:.0f} s"
    except KeyError as e:
        return rec.name, f"IGNORÉ montage : {e}"
    except Exception:
        return rec.name, "ERREUR " + traceback.format_exc(limit=2)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    cases = sys.argv[2].split(",") if len(sys.argv) > 2 else [f"chb{i:02d}" for i in range(1, 25)]
    recs = [r for c in cases for r in select_records(c, 3)]
    with Pool(n) as pool:
        for name, msg in pool.imap_unordered(process, recs):
            print(name, msg, flush=True)
