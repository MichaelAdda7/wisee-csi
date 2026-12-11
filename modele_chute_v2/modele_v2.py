"""
Modèle complet VERSION 2 : 07/12 + collecte n° 2 (collecte/donnees/, nouveau firmware, chutes variées).

État vide / immobile / mouvement : même modèle que modele_complet.py. Détecteur de chute : caractéristiques
v3 (chute_v3.py : profil d'énergie + vitesse, changement de position, RX, forme) et gradient boosting au lieu
de la forêt (testé le 09/12 sur la collecte 2 : AUC 0,46 -> 0,81 ; deux modèles séparés « on marchait » /
« on était immobile » n'apportaient rien). Le modèle porte "features": "v3" : temps_reel.py et
temps_reel_3rx.py calculent alors les bonnes caractéristiques (--model modele_complet_v2.joblib).
Données :
  - 07/12 : les mêmes 91 prises que modele_complet.py, retrouvées dans la nouvelle organisation du dépôt
    (acquisition/data/index.csv, colonne ancien_chemin), même personne, même classe, mêmes étiquettes ;
  - collecte 2 : chaque dossier de prise avec protocole.json (collecte_chutes.py). Chutes en marchant, depuis
    la chaise, et surtout l'APRÈS : immobile (A), bouge au sol (B), se relève (C), se relève et marche (D) ;
    gestes « pas chute » : entrées dans la pièce vide, s'allonger, s'asseoir par terre, ramasser, chaise.
    Le pic de chute est cherché entre 8 et 12,5 s (après le top : en marchant, l'énergie AVANT la chute
    peut dépasser celle de la chute, l'ancienne recherche 7-14 s se trompait).

Évaluation, toujours sur des prises que le modèle n'a pas vues :
  - 07/12 : personne inconnue (P1 / P2 / P3), comme avant ;
  - collecte : chaque passage (--personne de collecte_chutes.py) est coupé en 4 parts ; chaque part est
    testée par un modèle entraîné sur tout le reste. Avec --par-passage, chaque passage entier est testé
    par un modèle entraîné sans lui (à utiliser dès qu'il y a 2 passages, idéalement de 2 jours différents :
    c'est le vrai test « autre jour »).
  - référence : le modèle v1 (07/12 seul) sur les prises de la collecte.

Usage :
    python modele_v2.py                                   # tout collecte/donnees/
    python modele_v2.py --renommer ESSAI=P1               # le sujet « ESSAI » est la personne P1
    python modele_v2.py --par-passage                     # quand il y a au moins 2 passages
-> modele_complet_v2.joblib, results_modele_v2.txt
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import HistGradientBoostingClassifier

import chute_v3 as F3
import modele_complet as M
import train_chute as C
from dataset_wisee import RX

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if (HERE.parent / "csi_preprocess.py").exists() else HERE.parent / "CSI_Prep_PFE"  # dans le dépôt ou à côté
ANCIEN = "CLASSE_2026-12-07_S_milieu/"
# étiquettes de la collecte 2 -> état (0 vide, 1 immobile, 2 mouvement)
LABEL_MAP = dict(M.LABEL_MAP, au_sol_mouvement=2, releve=2, entree=2, ramasser=2, s_asseoir_sol=2, assis_sol=1)
SEUILS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
SEUIL = 0.05  # gradient boosting : probabilités tranchées ; bas = moins de chutes ratées (cf. results_modele_v2.txt)
N_PARTS = 4


def load_take(d, process_file, cfg):
    """-> (amplitudes filtrées, amplitudes non filtrées) par RX, tronquées à la même longueur."""
    r = [process_file(d / f"{rx}.csv", cfg)[0] for rx in RX]
    n = min(len(x["amp"]) for x in r)
    return [x["amp"][:n] for x in r], [x["amp_clean"][:n] for x in r]


def chute_model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0)


def take_dict(d, both, segs, cls, person, groupe, peak_fn, **extra):
    amps, cleans = both
    starts, Xs = M.state_windows(amps)
    ys = [LABEL_MAP.get(next((l for a, b, l in segs if a <= (s / M.FS + M.WIN_S / 2) < b), None), -1)
          for s in starts]
    e, centres, Xf = M.fall_windows(amps)
    p = peak_fn(e) if cls == "FA" else None
    yf = [1 if p is not None and abs(c - p) <= 2 else -1 if p is not None and abs(c - p) <= 12 else 0
          for c in centres]
    Xc = np.array([F3.features(amps, cleans, e, c) for c in centres])
    return dict(rel=d, cls=cls, person=person, groupe=groupe, segs=segs, Xs=Xs, ys=np.array(ys), Xf=Xf, Xc=Xc,
                yf=np.array(yf), centres=np.array(centres), peak=p, **extra)


def segs_of(d):
    return [(float(r["debut_s"]), float(r["fin_s"]), r["etiquette"])
            for r in csv.DictReader(open(d / "labels.csv", encoding="utf-8"))]


def charger_0712(repo, process_file, cfg):
    data = repo / "acquisition/data"
    rows = [r for r in csv.DictReader(open(data / "index.csv", encoding="utf-8"))
            if r["ancien_chemin"].startswith((ANCIEN + "01_", ANCIEN + "09_"))]
    takes = []
    for r in sorted(rows, key=lambda r: r["ancien_chemin"]):
        d, rel = data / r["chemin"], r["ancien_chemin"][len(ANCIEN):]
        try:
            amps = load_take(d, process_file, cfg)
        except Exception as e:  # mêmes prises écartées que modele_complet.py (trop trouées)
            print("  écartée :", rel, e)
            continue
        person = rel.split("/")[1] if "/P" in rel else None
        takes.append(take_dict(rel, amps, segs_of(d), rel.split("/")[-1].split("_")[0], person, person,
                               C.fall_peak, source="0712", apres="", geste=rel.split("/")[-1].split("_")[0]))
    persons = sorted({t["person"] for t in takes if t["person"]})
    for i, t in enumerate(t for t in takes if not t["person"]):  # pièces vides réparties (comme avant)
        t["person"] = t["groupe"] = persons[i % len(persons)]
    return takes


def pic_collecte(e):
    a, b = int(8 / C.STEP_S), int(12.5 / C.STEP_S)
    return a + int(np.argmax(e.mean(1)[a:b]))


def charger_collecte(racine, renommer, process_file, cfg):
    takes, par_passage = [], defaultdict(list)
    for pj in sorted(Path(racine).glob("*/*/*/protocole.json")):
        d = pj.parent
        if "_annulee" in d.name:
            continue
        pr = json.load(open(pj, encoding="utf-8"))
        try:
            amps = load_take(d, process_file, cfg)
        except Exception as e:
            print("  écartée :", d.name, e)
            continue
        sujet = pr["sujet"]
        passage = f"{pr['date']}/{sujet}"
        person = renommer.get(sujet.split("-")[0], sujet.split("-")[0])  # P1-2 = 2e passage de P1
        geste = "chute" if pr["classe"] == "chute" else d.name.split("_", 1)[1].rsplit("_", 1)[0].rstrip("0123456789")
        t = take_dict(f"collecte/{passage}/{d.name}", amps, segs_of(d), "FA" if pr["classe"] == "chute" else "NC",
                      person, None, pic_collecte, source="collecte", passage=passage, apres=pr.get("apres") or "",
                      geste=geste)
        takes.append(t)
        par_passage[passage].append(t)
    for passage, ts in par_passage.items():  # 4 parts par passage, chutes et non-chutes bien réparties
        for k, t in enumerate(sorted(ts, key=lambda t: (t["cls"], t["apres"], t["rel"]))):
            t["part"] = f"{passage}#{k % N_PARTS + 1}"
    return takes


def evaluer(takes, groupes):
    """Prédictions sur des prises jamais vues : pour chaque groupe, modèle entraîné sur tous les autres."""
    for g in groupes:
        tr = [t for t in takes if t["groupe"] != g and t["person"] != g]  # 07/12 : la personne testée
        #                                                         est aussi retirée de la collecte (--renommer)
        te = [t for t in takes if t["groupe"] == g]
        ms = M.rf().fit(*M.stack(tr, "Xs", "ys"))
        mf = chute_model().fit(*M.stack(tr, "Xc", "yf"))
        for t in te:
            t["smooth"] = M.smooth(ms.predict(t["Xs"]))
            t["pfall"] = mf.predict_proba(t["Xc"])[:, 1]


def rapport_alerte(takes, titre, seuil_retenu):
    lines = [titre, "Seuil | chutes détectées (par après A/B/C/D) | fausses alertes / prises sans chute"]
    fa = [t for t in takes if t["cls"] == "FA"]
    autres = [t for t in takes if t["cls"] != "FA"]
    for thr in SEUILS:
        det = sum(t["pfall"].max() >= thr for t in fa)
        par = Counter(t["apres"] for t in fa if t["pfall"].max() >= thr)
        tot = Counter(t["apres"] for t in fa)
        fp = [t["rel"].split("/")[-1] for t in autres if t["pfall"].max() >= thr]
        detail = ", ".join(f"{k} {par[k]}/{tot[k]}" for k in sorted(tot) if k) if any(tot) and "" not in tot else ""
        lines.append(f"  {thr:g}{' (retenu)' if thr == seuil_retenu else ''} | {det}/{len(fa)}"
                     + (f" ({detail})" if detail else "") + f" | {len(fp)}/{len(autres)} {fp if len(fp) <= 8 else ''}")
    return lines


def rapport_etat(takes, titre):
    y = np.concatenate([t["ys"][t["ys"] >= 0] for t in takes])
    s = np.concatenate([t["smooth"][t["ys"] >= 0] for t in takes])
    cm = M.confusion_matrix(y, s, labels=range(3))
    return [f"{titre} : précision {np.mean(s == y):.3f} ; rappel "
            + ", ".join(f"{n} {cm[i, i] / max(cm[i].sum(), 1):.2f}" for i, n in enumerate(M.STATES))]


def main():
    ap = argparse.ArgumentParser(description="Modèle v2 : 07/12 + collecte 2")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--collecte", default=str(HERE / "collecte/donnees"))
    ap.add_argument("--renommer", nargs="*", default=[], help="SUJET=PERSONNE, ex. ESSAI=P1")
    ap.add_argument("--par-passage", action="store_true", help="tester chaque passage entier (≥ 2 passages)")
    ap.add_argument("--seuil", type=float, default=SEUIL)
    ap.add_argument("-o", "--out", default=str(HERE / "modele_complet_v2.joblib"))
    a = ap.parse_args()

    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo))
    from csi_preprocess import Config, process_file
    cfg = Config(normalize="none")
    renommer = dict(x.split("=", 1) for x in a.renommer)

    t0712 = charger_0712(repo, process_file, cfg)
    tcol = charger_collecte(a.collecte, renommer, process_file, cfg)
    passages = sorted({t["passage"] for t in tcol})
    if not tcol:
        sys.exit(f"Aucune prise de collecte dans {a.collecte}")
    if a.par_passage and len(passages) < 2:
        sys.exit(f"--par-passage demande au moins 2 passages (trouvé : {passages})")
    for t in tcol:
        t["groupe"] = t["passage"] if a.par_passage else t["part"]
    takes = t0712 + tcol

    lines = [f"07/12 : {len(t0712)} prises ({sum(t['cls'] == 'FA' for t in t0712)} chutes) · collecte : "
             f"{len(tcol)} prises ({sum(t['cls'] == 'FA' for t in tcol)} chutes), passages {', '.join(passages)}",
             "Collecte, gestes : " + ", ".join(f"{g} {n}" for g, n in Counter(t["geste"] for t in tcol).items()),
             f"Test collecte : {'passage entier jamais vu' if a.par_passage else f'{N_PARTS} parts par passage'} ; "
             "07/12 : personne inconnue", ""]

    # référence : modèle v1 (07/12 seul) sur la collecte
    v1 = joblib.load(HERE / "modele_complet_v1.joblib")  # pickle produit par l'équipe
    for t in tcol:
        t["pfall"] = v1["chute"].predict_proba(t["Xf"])[:, 1]
        t["smooth"] = M.smooth(v1["etat"].predict(t["Xs"]))
    lines += rapport_alerte(tcol, "=== Référence : modèle v1 (07/12 seul) sur la collecte ===", v1["seuil"])
    lines += rapport_etat(tcol, "  état (v1)") + [""]

    evaluer(takes, sorted({t["groupe"] for t in takes}))
    lines += rapport_alerte(tcol, "=== Modèle v2 sur la collecte (prises jamais vues) ===", a.seuil)
    lines += rapport_etat(tcol, "  état (v2)")
    for g in sorted({t["geste"] for t in tcol} - {"chute"}):
        ts = [t for t in tcol if t["geste"] == g]
        lines.append(f"  fausses alertes « {g} » au seuil {a.seuil:g} : {sum(t['pfall'].max() >= a.seuil for t in ts)}/{len(ts)}")
    lines += [""] + rapport_alerte(t0712, "=== Modèle v2 sur le 07/12 (personne inconnue ; v1 : 31/32, 9/56 à 0,3) ===",
                                   a.seuil)
    lines += rapport_etat(t0712, "  état (v2) ; v1 : 0.742")
    y = np.array([t["cls"] == "FA" for t in takes], int)
    s = np.array([t["pfall"].max() for t in takes])
    lines += [""] + M.binary_stats(f"Tout (07/12 + collecte) PAR PRISE ({y.sum()} chutes / {len(y) - y.sum()} sans)",
                                   y, s, a.seuil)

    report = "\n".join(lines)
    print(report)
    joblib.dump({"etat": M.rf().fit(*M.stack(takes, "Xs", "ys")),
                 "chute": chute_model().fit(*M.stack(takes, "Xc", "yf")), "features": "v3",
                 "states": M.STATES, "seuil": a.seuil, "version": "modele_complet_v2",
                 "donnees": {"0712": len(t0712), "collecte": passages}}, a.out)
    (HERE / "resultats/results_modele_v2.txt").write_text(report + "\n", encoding="utf-8")
    print(f"\n-> {a.out}, resultats/results_modele_v2.txt")


if __name__ == "__main__":
    main()
