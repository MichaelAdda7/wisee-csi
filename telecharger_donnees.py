"""Télécharge et décompresse les données CSI publiées en « Release » GitHub.

    python telecharger_donnees.py                 # toutes les séances
    python telecharger_donnees.py 2026-12-09      # une seule séance

Les archives se décompressent dans acquisition/data/ (chemins conservés). Rien d'autre n'est modifié.
"""
import sys
import urllib.request
import zipfile
from pathlib import Path

DEPOT = "MichaelAdda7/wisee-csi"        # propriétaire/nom du dépôt GitHub
VERSION = "donnees-v1"                  # étiquette de la Release
SEANCES = ["2026-12-07", "2026-12-09", "2026-12-10", "2026-12-11"]

ICI = Path(__file__).resolve().parent
voulues = sys.argv[1:] or SEANCES
for s in voulues:
    nom = "wisee_donnees_%s.zip" % s
    zf = ICI / nom
    if not zf.exists():
        url = "https://github.com/%s/releases/download/%s/%s" % (DEPOT, VERSION, nom)
        print("téléchargement", url)
        urllib.request.urlretrieve(url, zf)
    with zipfile.ZipFile(zf) as z:
        for m in z.namelist():                      # sécurité : rien en dehors de acquisition/data/
            if not m.startswith("acquisition/data/") or ".." in m:
                sys.exit("archive inattendue : %s" % m)
        z.extractall(ICI)
    print(nom, "->", ICI / "acquisition" / "data")
