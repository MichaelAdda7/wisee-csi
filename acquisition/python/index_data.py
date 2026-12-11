# -*- coding: utf-8 -*-
"""
WISEE - index global des prises de acquisition/data (une ligne par prise) -> data/index.csv

Arborescence (depuis le 09/12/2026) :
  data/<AAAA-MM-JJ>/[<variante>/]<activite>_<NNN>/
        RX1.csv ... RXn.csv   (129 colonnes : timestamp_ms + 64 sous-porteuses LLTF im/re)
        labels.csv            (debut_ms, fin_ms, debut_s, fin_s, etiquette, detail)
        protocole.json        (activite, detail, zone, sens, nb_rx, nb_personnes, ancien_chemin...)
        summary.json          (trames/s, pertes, synchronisation des RX)
  variante = ce qui change le montage ce jour-la : 1RX_gain_libre, 2RX, 2pers, S_milieu...

Usage : python index_data.py            (data/ a cote de ce dossier python/)
        python index_data.py chemin/vers/data
"""
import csv
import glob
import json
import os
import re
import sys

RX_TOUS = ["RX1", "RX2", "RX3", "RX4"]
SEUIL_PERTES = 5
DATA = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
RE_PRISE = re.compile(r"^[a-z][a-z0-9-]*_\d{3}$")
COLONNES = (["chemin", "date", "variante", "activite", "numero", "detail", "zone", "sens", "nb_rx",
             "nb_personnes", "heure", "duree_s"]
            + ["fps_%s" % r for r in RX_TOUS] + ["pertes_%s_pct" % r for r in RX_TOUS]
            + ["fps_min", "pertes_max_pct", "trames_communes_pct", "qualite", "ancien_chemin"])


def est_prise(d):
    return RE_PRISE.match(os.path.basename(d)) is not None and os.path.exists(os.path.join(d, "RX1.csv"))


def lister_prises(data=DATA):
    res = []
    for racine, dirs, fichiers in os.walk(data):
        dirs[:] = sorted(x for x in dirs if not x.startswith("_"))
        if est_prise(racine):
            res.append(racine)
            dirs[:] = []
    return sorted(res)


def ligne(d, data=DATA):
    rel = os.path.relpath(d, data).replace("\\", "/")
    parts = rel.split("/")
    nom = parts[-1]
    act, num = nom.rsplit("_", 1)
    p = {}
    if os.path.exists(os.path.join(d, "protocole.json")):
        p = json.load(open(os.path.join(d, "protocole.json"), encoding="utf-8"))
    s = {}
    if os.path.exists(os.path.join(d, "summary.json")):
        s = json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))
    r = s.get("receivers", {})
    dec = (p.get("csv_decoupe") or {}).get("par_rx", {})
    duree = p.get("duree_scenario_s") or (max(v.get("duration_s", 0) for v in r.values()) if r else "")
    fps = {}
    for k in RX_TOUS:
        if k in dec and p.get("duree_scenario_s"):
            fps[k] = round(dec[k]["lignes_gardees"] / p["duree_scenario_s"], 1)
        elif k in r:
            fps[k] = r[k].get("mean_fps", "")
        else:
            fps[k] = ""
    pertes = {k: (r[k].get("loss_pct", "") if k in r else "") for k in RX_TOUS}
    vals_fps = [v for v in fps.values() if v != ""]
    vals_p = [v for v in pertes.values() if v != ""]
    frames = min((v.get("frames", 0) for v in r.values()), default=0)
    pmax = max(vals_p) if vals_p else ""
    q = "inutilisable" if (not r or frames < 100) else ("ok" if pmax != "" and pmax <= SEUIL_PERTES else "degradee")
    h = s.get("date", "")
    heure = "%s:%s:%s" % (h[9:11], h[11:13], h[13:15]) if len(h) == 15 else ""
    return {"chemin": rel, "date": parts[0], "variante": "/".join(parts[1:-1]), "activite": act,
            "numero": num, "detail": p.get("detail", ""), "zone": p.get("zone") or "",
            "sens": p.get("sens") or "", "nb_rx": p.get("nb_rx") or len(r),
            "nb_personnes": p.get("nb_personnes", ""), "heure": heure, "duree_s": duree,
            **{"fps_%s" % k: fps[k] for k in RX_TOUS}, **{"pertes_%s_pct" % k: pertes[k] for k in RX_TOUS},
            "fps_min": min(vals_fps) if vals_fps else "", "pertes_max_pct": pmax,
            "trames_communes_pct": s.get("sync", {}).get("common_pct_of_emitted", ""), "qualite": q,
            "ancien_chemin": p.get("ancien_chemin", "")}


def construire_index(data=DATA, quiet=False):
    rows = [ligne(d, data) for d in lister_prises(data)]
    with open(os.path.join(data, "index.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLONNES)
        w.writeheader()
        w.writerows(rows)
    if not quiet:
        n = {k: sum(1 for x in rows if x["qualite"] == k) for k in ("ok", "degradee", "inutilisable")}
        print("%d prises -> %s  %s" % (len(rows), os.path.join(data, "index.csv"), n))
    return rows


if __name__ == "__main__":
    construire_index(sys.argv[1] if len(sys.argv) > 1 else DATA)
