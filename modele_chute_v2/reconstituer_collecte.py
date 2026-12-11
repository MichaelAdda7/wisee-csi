"""Reconstitue le dossier collecte/donnees/ attendu par modele_v2.py à partir des données publiées.

Les prises de la collecte de chutes du 09/12 sont rangées dans acquisition/data/2026-12-09/S_milieu/ ; leur chemin
d'origine est dans protocole.json (« ancien_chemin » : .../collecte/donnees/<date>/<sujet>/<prise>).
Ce script les recopie sous modele_chute_v2/collecte/donnees/<date>/<sujet>/<prise>/, puis :

    python modele_chute_v2/reconstituer_collecte.py          # depuis la racine du dépôt
    cd modele_chute_v2 && python modele_v2.py --renommer ESSAI=P1 -o modele_reentraine.joblib
"""
import json
import shutil
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
DATA = ICI.parent / "acquisition" / "data"
SORTIE = ICI / "collecte" / "donnees"

n = 0
for pj in sorted(DATA.glob("*/*/*/protocole.json")):
    ancien = json.load(open(pj, encoding="utf-8")).get("ancien_chemin") or ""
    if "collecte/donnees/" not in ancien:
        continue
    dest = SORTIE / ancien.split("collecte/donnees/", 1)[1]
    if not dest.exists():
        shutil.copytree(pj.parent, dest)
    n += 1
if not n:
    sys.exit("Aucune prise de collecte trouvée : télécharger d'abord les données (python telecharger_donnees.py)")
print(n, "prises de collecte dans", SORTIE)
