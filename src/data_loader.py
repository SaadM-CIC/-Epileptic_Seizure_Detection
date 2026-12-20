"""Chargement des données CHB-MIT.

Fonctions :
- lecture des fichiers ``chbXX-summary.txt`` (source des étiquettes de crise) ;
- téléchargement des EDF depuis le miroir officiel PhysioNet ;
- lecture d'un EDF avec MNE et sélection du sous-ensemble commun de canaux.

Les EDF de CHB-MIT ne contiennent pas les crises comme annotations internes :
les bornes ictales viennent uniquement des fichiers summary.
"""
from __future__ import annotations

import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config


@dataclass
class Record:
    """Un fichier EDF et ses crises (en secondes depuis le début du fichier)."""

    case: str
    name: str
    seizures: list[tuple[float, float]] = field(default_factory=list)

    @property
    def path(self) -> Path:
        return config.DATA_RAW / self.case / self.name

    @property
    def has_seizure(self) -> bool:
        return len(self.seizures) > 0


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
_START = re.compile(r"Seizure\s*\d*\s*Start Time:\s*(\d+)\s*seconds?", re.I)
_END = re.compile(r"Seizure\s*\d*\s*End Time:\s*(\d+)\s*seconds?", re.I)


def parse_summary(case: str) -> dict[str, Record]:
    """Lit ``chbXX-summary.txt`` et renvoie {nom_fichier: Record}.

    Les fichiers sans crise peuvent être absents du summary (chb24) :
    ``list_records`` complète avec la liste officielle RECORDS.
    """
    text = (config.DATA_RAW / case / f"{case}-summary.txt").read_text(errors="ignore")
    records: dict[str, Record] = {}
    for block in text.split("File Name:")[1:]:
        name = block.split()[0].strip()
        starts = [float(s) for s in _START.findall(block)]
        ends = [float(e) for e in _END.findall(block)]
        if len(starts) != len(ends):
            raise ValueError(f"{case}/{name}: {len(starts)} débuts pour {len(ends)} fins")
        records[name] = Record(case, name, list(zip(starts, ends)))
    return records


def list_records(case: str) -> list[Record]:
    """Tous les fichiers EDF d'un cas (RECORDS officiel + crises du summary)."""
    summary = parse_summary(case)
    names = []
    records_file = config.DATA_RAW / "RECORDS"
    if records_file.exists():
        names = [line.split("/")[1].strip() for line in records_file.read_text().splitlines()
                 if line.startswith(case + "/")]
    names = sorted(set(names) | set(summary))
    return [summary.get(n, Record(case, n, [])) for n in names]


def get_seizure_intervals(case: str) -> dict[str, list[tuple[float, float]]]:
    """{fichier: [(début, fin), ...]} pour les fichiers contenant des crises."""
    return {n: r.seizures for n, r in parse_summary(case).items() if r.has_seizure}


def select_records(case: str, n_interictal: int = 3) -> list[Record]:
    """Sous-ensemble utilisé dans le projet : tous les fichiers avec crise,
    plus ``n_interictal`` fichiers sans crise répartis régulièrement dans
    l'enregistrement (pour couvrir veille et sommeil)."""
    recs = list_records(case)
    ictal = [r for r in recs if r.has_seizure]
    inter = [r for r in recs if not r.has_seizure]
    if n_interictal and inter:
        idx = np.unique(np.linspace(0, len(inter) - 1, min(n_interictal, len(inter))).round().astype(int))
        inter = [inter[i] for i in idx]
    else:
        inter = []
    return sorted(ictal + inter, key=lambda r: r.name)


# --------------------------------------------------------------------------- #
# Téléchargement
# --------------------------------------------------------------------------- #
def download_record(rec: Record, overwrite: bool = False) -> Path:
    """Télécharge un EDF depuis le miroir PhysioNet (accès ouvert, licence ODC-By)."""
    rec.path.parent.mkdir(parents=True, exist_ok=True)
    if rec.path.exists() and not overwrite:
        return rec.path
    url = f"{config.PHYSIONET_URL}/{rec.case}/{urllib.parse.quote(rec.name)}"  # "chb02_16+.edf"
    tmp = rec.path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(rec.path)
    return rec.path


# --------------------------------------------------------------------------- #
# Lecture EDF
# --------------------------------------------------------------------------- #
def _canonical(name: str) -> str:
    """'T8-P8-0' -> 'T8-P8' ; met en majuscules."""
    name = name.upper().strip()
    return re.sub(r"-\d+$", "", name)


def load_record(rec: Record | str | Path, channels: list[str] | None = None,
                return_raw: bool = False):
    """Lit un EDF et renvoie (data [C, N] en µV, fs, noms de canaux).

    Seule la première occurrence de chaque canal demandé est gardée
    (T8-P8 apparaît deux fois). Lève ``KeyError`` si un canal manque
    (montage différent, par exemple certains fichiers de chb12).
    """
    import mne

    path = rec.path if isinstance(rec, Record) else Path(rec)
    channels = channels or config.CHANNELS
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    lookup: dict[str, str] = {}
    for ch in raw.ch_names:
        lookup.setdefault(_canonical(ch), ch)
    fs = float(raw.info["sfreq"])
    missing = [c for c in channels if c not in lookup]
    if not missing:
        picks = [lookup[c] for c in channels]
        raw.pick(picks)
        raw.load_data(verbose="ERROR")
        data = raw.get_data(picks=picks) * 1e6  # V -> µV
    else:
        # Montage référentiel (certains fichiers de chb12 : 'F7-CS2', 'T7-CS2'...).
        # Avec une référence commune R : (A - R) - (B - R) = A - B, donc chaque
        # dérivation bipolaire se reconstruit exactement par différence.
        # Variante : électrodes nommées seules ('F7', 'T7'... chb12_28 et 29),
        # référence implicite commune ; '01' est une coquille pour 'O1'.
        refs = {}
        for ch in raw.ch_names:
            a, _, r = _canonical(ch).partition("-")
            a = {"01": "O1"}.get(a, a)
            refs.setdefault(r or "REF", {}).setdefault(a, ch)
        ref = next((r for r, el in refs.items()
                    if all(set(c.split("-")) <= set(el) for c in missing)), None)
        if ref is None:
            raise KeyError(f"{path.name}: canaux absents {missing}")
        raw.load_data(verbose="ERROR")
        rows = []
        for c in channels:
            if c in lookup:
                rows.append(raw.get_data(picks=[lookup[c]])[0])
            else:
                a, b = c.split("-")
                rows.append(raw.get_data(picks=[refs[ref][a]])[0] - raw.get_data(picks=[refs[ref][b]])[0])
        data = np.vstack(rows) * 1e6
    if return_raw:
        return data, fs, channels, raw
    return data, fs, channels


def seizure_mask(n_samples: int, fs: float, seizures: list[tuple[float, float]]) -> np.ndarray:
    """Vecteur booléen par échantillon : True pendant une crise."""
    mask = np.zeros(n_samples, dtype=bool)
    for s, e in seizures:
        mask[int(s * fs):int(e * fs)] = True
    return mask
