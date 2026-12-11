# -*- coding: utf-8 -*-
"""
LECTURE DES SÉANCES DE MESURE, quelle que soit l'organisation des dossiers.

Deux organisations coexistent :
  - ANCIENNE (jusqu'au 07/12) : acquisition/data/CLASSE_<date>[_<montage>]/<NN_bloc>/[<sujet>/]<prise>/
      01_vide/vide_NNN · 02_localisation/P1/ordreN_NNN · 09_prises/<P1|P2|P3|vide>/<CLASSE>_<Px>_NN ·
      10_test_aveugle/TEST_NNN · 11_positions_aveugle/positions16_NNN
  - NOUVELLE (réorganisation du 09/12, reorganiser_data.py) : acquisition/data/<date>/[<variante>/]<activité>_<NNN>/
      avec, dans protocole.json : sujet, activite, bloc, zone, ancien_chemin ; et acquisition/data/index.csv.

Une « séance » = un dossier qui contient des prises (CLASSE_2026-12-07_S_milieu ou 2026-12-07/S_milieu).
Ne jamais mélanger deux séances dans un même modèle (empreinte propre au montage ET à l'état des cartes).

Activités (noms de la nouvelle organisation) : vide, test, localisation, allers-retours, positions-aveugle, aveugle,
debout, assis, marche, s-asseoir, se-lever, s-allonger, chute, + blocs du jour J (enchainement, faux-amis,
respiration, marche-libre...).
"""
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "acquisition", "data"))
CLASSE_OF = {"EMPTY": "vide", "ST": "debout", "SI": "assis", "WA": "marche", "SD": "s-asseoir", "GU": "se-lever",
             "LD": "s-allonger", "FA": "chute"}
OLD_BLOCS = {"00_test": "test", "01_vide": "vide", "03_marche_libre": "marche-libre", "04_chutes": "chute",
             "05_faux_amis": "faux-amis", "06_enchainements": "enchainement", "07_respiration": "respiration",
             "10_test_aveugle": "aveugle", "11_positions_aveugle": "positions-aveugle",
             "13_serie_chutes": "serie-chutes"}
NOT_TRAINING = ("test", "aveugle")                       # sans vérité exploitable
_SUBJ = re.compile(r"^P\d+$")


def _proto(d):
    p = os.path.join(d, "protocole.json")
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except ValueError:
            return {}
    return {}


def is_take(d):
    return os.path.exists(os.path.join(d, "labels.csv")) and bool(glob.glob(os.path.join(d, "RX*.csv")))


def info(d):
    """Dossier de prise -> {dir, activite, sujet, bloc, zone, nom}. sujet : P1.. ; « vide » pour la salle vide ;
    « inconnu » si une personne est présente mais n'est pas renseignée."""
    d = os.path.normpath(d)
    j = _proto(d)
    parts = d.replace("\\", "/").split("/")
    act = j.get("activite")
    bloc = j.get("bloc")
    if not act:                                              # ancienne organisation : déduite du chemin
        for k, v in OLD_BLOCS.items():
            if k in parts:
                act = v
                bloc = bloc or ("vide" if v == "vide" else v)
        if "02_localisation" in parts:
            act = "allers-retours" if parts[-1].startswith("A1-") else "localisation"
            bloc = bloc or "localisation"
        if "09_prises" in parts:
            act = CLASSE_OF.get(parts[-1].split("_")[0], parts[-1].split("_")[0].lower())
            bloc = "prises"
        if "11_positions_aveugle" in parts and not parts[-1].startswith("positions"):
            act = "aveugle"                                  # POS_001/002 : positions sans vérité
    if not act:
        act = re.sub(r"_\d+$", "", parts[-1])
    sujet = (j.get("sujet") or "").strip()
    if not _SUBJ.match(sujet):
        sujet = next((p for p in parts if _SUBJ.match(p)), "")
    if not sujet:
        sujet = "vide" if act == "vide" else "inconnu"
    return {"dir": d, "activite": act, "sujet": sujet, "bloc": bloc or "", "zone": j.get("zone") or "",
            "nom": parts[-1], "ancien_chemin": j.get("ancien_chemin") or ""}


def is_empty_reference(t):
    """Prise de référence « salle vide » (ancienne 01_vide) : activité vide hors bloc « prises » (EMPTY_NN)."""
    return t["activite"] == "vide" and t["bloc"] != "prises"


def takes(seance):
    """Toutes les prises d'une séance (récursif), triées par chemin."""
    out = []
    for root, dirs, _ in os.walk(seance):
        dirs.sort()
        if "_rejets" in root.replace("\\", "/").split("/"):
            continue
        if is_take(root):
            out.append(info(root))
    return out


def seances(data=DATA):
    """Toutes les séances (dossiers contenant directement des prises ou des blocs), anciennes et nouvelles."""
    out = []
    for d in sorted(glob.glob(os.path.join(data, "CLASSE_*"))):
        out.append(os.path.normpath(d))
    for d in sorted(glob.glob(os.path.join(data, "20??-??-??"))):
        subs = [s for s in sorted(glob.glob(os.path.join(d, "*"))) if os.path.isdir(s)]
        if any(is_take(s) for s in subs):
            out.append(os.path.normpath(d))
        out += [os.path.normpath(s) for s in subs if not is_take(s)]
    return out


def resolve(name, data=DATA):
    """« CLASSE_2026-12-07_S_milieu », « 2026-12-07/S_milieu », chemin absolu ... -> dossier de séance.
    Une ancienne CLASSE_* absente est retrouvée dans la nouvelle organisation via ancien_chemin."""
    if name is None:
        return latest(data)
    for cand in (name, os.path.join(data, name)):
        if os.path.isdir(cand):
            return os.path.normpath(cand)
    m = re.match(r"CLASSE_(\d{4}-\d{2}-\d{2})_?(.*)$", os.path.basename(name.rstrip("/\\")))
    if m:
        cand = os.path.join(data, m.group(1), m.group(2)) if m.group(2) else os.path.join(data, m.group(1))
        if os.path.isdir(cand):
            return os.path.normpath(cand)
    raise SystemExit("séance %s introuvable dans %s ; disponibles : %s"
                     % (name, data, ", ".join(os.path.relpath(s, data) for s in seances(data))))


def latest(data=DATA, activites=("localisation", "vide")):
    """Séance la plus récente (par date dans le nom) contenant une des activités, nouvelle organisation de préférence."""
    def key(s):
        m = re.search(r"(\d{4}-\d{2}-\d{2})", s)
        return (m.group(1) if m else "", not os.path.basename(s).startswith("CLASSE_"), s)
    ss = [s for s in seances(data) if any(t["activite"] in activites for t in takes(s))]
    if not ss:
        raise SystemExit("aucune séance dans %s" % data)
    return max(ss, key=key)


def name(seance, data=DATA):
    return os.path.relpath(seance, data).replace("\\", "/")
