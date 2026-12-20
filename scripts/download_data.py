"""Télécharge le sous-ensemble CHB-MIT utilisé : tous les fichiers avec crise
+ N fichiers sans crise par cas.  Usage : python -m scripts.download_data [N]"""
import sys
from concurrent.futures import ThreadPoolExecutor

from src import config
from src.data_loader import download_record, select_records

n_inter = int(sys.argv[1]) if len(sys.argv) > 1 else 3
recs = [r for i in range(1, 25) for r in select_records(f"chb{i:02d}", n_inter)]
print(f"{len(recs)} fichiers à télécharger", flush=True)
with ThreadPoolExecutor(4) as ex:
    for i, p in enumerate(ex.map(download_record, recs), 1):
        if i % 10 == 0:
            print(i, p.name, flush=True)
print("terminé")
