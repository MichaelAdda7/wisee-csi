"""Adaptateur : branche la localisation de Jérémy (interface/direct.py, branche « localisation-direct »,
NON modifiée) dans le dashboard (skeleton/dashboard_direct.py), à la place de notre méthode D.

Pourquoi (skeleton/comparer_localisation.py, mêmes découpages, 176 arrêts, passages déjà vus donc indicatif) :
LDA de Jérémy case 83 %, zone 94 % ; notre méthode D case 62 %, zone 76 % ; fusion des deux case 80 %, zone 89 %.

Ce qu'on appelle chez lui, tel quel :
  entrainer(campagne, prises, REGLAGE)  -> LDA sur la moyenne brute des 47 sous-porteuses x 4 RX (fenêtres 2 s),
                                          seuil de mouvement, référence pièce vide (même montage, RSSI à ±3 dB)
  Direct.ajouter / Direct.calculer      -> probabilités lissées, présence (pièce vide / immobile / mouvement)
  Direct.lancer_recalibration           -> recalibration rapide : 15 s immobile sur A1, A4, D4, D1
Le modèle s'entraîne au démarrage sur les passages « ordre » de la séance donnée : il faut une calibration
du jour, avec le même montage (acquisition/PROTOCOLE_LOCALISATION.md).
"""
import sys
import time
from pathlib import Path

import numpy as np

from . import localisation_rapport as R

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "interface"))
import direct as JD                                   # noqa: E402  (interface/direct.py de Jérémy)

GRID, ZONES, ZONE_OF = R.GRID, R.ZONES, R.ZONE_OF
HOLD_S = 1.5                                          # une case entre dans la trace si elle reste en tête 1,5 s


def derniere_calibration():
    """Séance (dossier CLASSE_*) dont le passage « ordre » complet est le plus récent."""
    best = None
    for lab in JD.b.DONNEES.glob("CLASSE_*/02_localisation/*/ordre*/labels.csv"):
        if sum(1 for _ in open(lab, encoding="utf-8")) < 30:          # passage interrompu
            continue
        if best is None or lab.stat().st_mtime > best[0]:
            best = (lab.stat().st_mtime, lab.parents[3].name)
    if best is None:
        raise SystemExit("aucune séance avec un passage « ordre » complet dans %s" % JD.b.DONNEES)
    return best[1]


class JeremyLoc(object):
    def __init__(self, campagne, prises=None):
        if campagne == "auto":
            campagne = derniere_calibration()
        camp = JD.b.DONNEES / campagne
        if not camp.exists():
            raise SystemExit("séance introuvable pour la localisation : %s" % camp)
        prises = prises or [Path(n).name for n, p in JD.b.prises_campagne(camp, "02_localisation/*/ordre*")
                            if (p / "labels.csv").exists()
                            and sum(1 for _ in open(p / "labels.csv", encoding="utf-8")) >= 30]   # passages complets
        if not prises:
            raise SystemExit("aucun passage « ordre » dans %s : enregistrer d'abord la calibration" % camp.name)
        print("Localisation (modèle de Jérémy) : calibration sur %s / %s ..." % (campagne, ", ".join(prises)))
        cal = JD.entrainer(camp, prises, dict(JD.REGLAGE))
        rv = cal["ref_vide"]
        print("  %d fenêtres ; pièce vide : %s" % (cal["n"], ", ".join(rv["sur"]) if rv else "aucune (non détectable)"))
        self.D = JD.Direct(cal, dict(JD.REGLAGE), {"campagne": campagne, "calibration": prises})
        self.rssi_calib = cal["rssi"]
        self.info = {"modele": "LDA de Jérémy (%s, %s)" % (campagne, " ".join(prises)), "passages": prises, "cv": None}
        self.ref = True                               # pas de calibration salle vide au démarrage (référence enregistrée)
        self.fallback_ref = True
        self.arrival = {}
        self.trace, self.cand, self.last = [], (None, 0.0), None

    # interface attendue par le dashboard -----------------------------------------------------------
    def push(self, rx, t_ms, v):
        v = np.asarray(v, float)
        amp = np.sqrt(v[0::2] ** 2 + v[1::2] ** 2)[JD.b.SC_UTILES]      # comme recevoir_udp de Jérémy
        if amp.mean() > 0:
            self.D.ajouter(rx, float(t_ms), amp)
            self.arrival[rx] = time.time()

    def recalibrer(self):
        """Bouton « recalibrer » : recalibration rapide de Jérémy (4 coins)."""
        self.D.lancer_recalibration()
        self.trace, self.cand, self.last = [], (None, 0.0), None

    def step(self, now_s, present=True):
        with self.D.verrou:
            last = [d[-1][0] for d in self.D.tampons.values() if d]
        if not last:
            return {"etat": "attente"}
        self.D.calculer(max(last))                    # horloge = dernière trame reçue
        e = self.D.etat
        n_rx = sum(1 for rx in JD.b.RX if time.time() - self.arrival.get(rx, 0) < 1.5)
        out = {"rx": n_rx, "activite": e.get("activite"), "correction": e.get("correction"),
               "rssi_ecart": {rx: (round(v["direct"] - v["calib"], 1) if v["direct"] is not None and v["calib"] is not None
                                   else None) for rx, v in e.get("rssi", {}).items()}}
        if all(v is None for v in out["rssi_ecart"].values()):     # RSSI non transmis par la réception du dashboard
            out["rssi_ecart"] = None
        if e.get("recal"):
            r = e["recal"]
            out.update(etat="calibration", message="RECALIBRATION %d/%d : %s sur %s (encore %d s)"
                       % (r["etape"], r["total"], "allez" if r["phase"] == "déplacement" else "restez IMMOBILE",
                          r["coin"], r["reste_s"]), reste_s=r["reste_s"])
            return out
        if e.get("etat") == "signal perdu" or "probas" not in e:
            out.update(etat="attente")
            return out
        ps = np.array([e["probas"].get(c, 0.0) for c in GRID])
        pz = R.zone_proba(ps[None])[0]
        best = e["case"]
        if best != self.cand[0]:
            self.cand = (best, now_s)
        if not e["absent"] and best != self.last and now_s - self.cand[1] >= HOLD_S:
            self.last = best
            self.trace = (self.trace + [best])[-12:]
        out.update(etat="absent" if e["absent"] else "ok", case=best, confiance=round(float(e["confiance"]), 3),
                   case_sure=e.get("case_affichee") is not None,
                   zone=ZONES[int(pz.argmax())], confiance_zone=round(float(pz.max()), 3),
                   probas=[round(float(v), 3) for v in ps], grille=GRID,
                   en_mouvement=e.get("etat") == "mouvement", trace=self.trace)
        return out
