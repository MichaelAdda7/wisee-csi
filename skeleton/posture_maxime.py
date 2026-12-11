"""Adaptateur : branche le modèle de Maxime (dossier modele_chute_v2/, branche « Maxime », NON modifié)
dans le dashboard (skeleton/dashboard_direct.py).

Reproduit à l'identique la boucle de modele_chute_v2/temps_reel.py (mode --rejouer : trames déjà ordonnées
LLTF, horloge = dernière trame reçue) en appelant ses propres fonctions :
    RxBuffer (tampon 12 s par RX) -> temps_reel.analyse (pré-traitement csi_preprocess + modèle) ->
    vote majoritaire sur les SMOOTH dernières analyses -> suivi_simple.SuiviSimple (alerte chute).
Rien n'est réentraîné ni réglé ici : seuil = celui enregistré dans le modèle (sauf --seuil-chute).
États affichés : vide / immobile / mouvement, et « chute » pendant CHUTE_S secondes après une alerte.
"""
import collections
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MDIR = os.path.join(ROOT, "modele_chute_v2")
CKPT = os.path.join(MDIR, "modele_complet_v2.joblib")
# Correspondance IP -> nom utilisée par Maxime pour lancer son modèle depuis l'échange RX1 <-> RX3 du 09/12
# (« python temps_reel.py --map ... ») : les noms suivent le COIN (convention du 07/12 : RX1 en A1), pas la carte.
MAXIME_MAP = ["192.168.4.203=RX1", "192.168.4.202=RX2", "192.168.4.201=RX3", "192.168.4.204=RX4"]


class MaximePosture(object):
    def __init__(self, path=CKPT, seuil=None, ipmap=None, source_map=None):
        """ipmap : liste « IP=RX » vue par le modèle (défaut MAXIME_MAP) ; source_map : {IP: nom} utilisé par la
        réception du dashboard. Les trames reçues sous le nom source_map[ip] sont données au modèle sous ipmap[ip]."""
        for p in (ROOT, os.path.join(ROOT, "acquisition", "python"), MDIR):
            if p not in sys.path:
                sys.path.insert(0, p)
        import joblib
        import csi_preprocess as cp
        import temps_reel as TR
        from suivi_simple import CHUTE_S, SuiviSimple
        self.TR, self.cp = TR, cp
        self.cfg = cp.Config(normalize="none")            # comme temps_reel.main()
        self.ck = joblib.load(path)                       # pickle produit par l'équipe
        self.seuil = float(seuil if seuil is not None else self.ck["seuil"])
        self.states = list(self.ck["states"])
        self.groups = self.states + ["chute"]
        self.chute_s = CHUTE_S
        self.nom = "%s (Maxime)" % self.ck.get("version", os.path.basename(path))
        self.SuiviSimple = SuiviSimple
        ipmap = dict(m.split("=", 1) for m in (ipmap or MAXIME_MAP))
        src = source_map or {"192.168.4.%d" % (200 + i): "RX%d" % i for i in range(1, 5)}
        self.rename = {src[ip]: rx for ip, rx in ipmap.items() if ip in src}
        if sorted(self.rename.values()) != sorted(TR.RX):
            raise SystemExit("correspondance IP du modèle de Maxime incomplète : %s" % ipmap)
        self.map_txt = " ".join("%s=%s" % (ip, rx) for ip, rx in sorted(ipmap.items()))
        self.reset()

    def reset(self):
        self.bufs = {rx: self.TR.RxBuffer() for rx in self.TR.RX}
        self.hist = collections.deque(maxlen=self.TR.SMOOTH)
        self.arrival = {}                                 # heure PC de la dernière trame reçue, par RX
        self.suivi = self.SuiviSimple(self.seuil, self.TR.TICK_S)
        self.dernier_vecteur, self.dernier_p = None, None

    def push(self, rx, t_ms, v):
        rx = self.rename.get(rx)
        if rx in self.bufs:
            self.bufs[rx].add(float(t_ms), v)
            self.arrival[rx] = time.time()

    def vecteur(self):
        """Caractéristiques de chute EXACTES utilisées par le modèle de Maxime à l'instant courant
        (même calcul que temps_reel.analyse / predire, avec ses fonctions, sans rien changer)."""
        TR, bufs = self.TR, self.bufs
        t_end = min(max(bufs[rx].t) for rx in TR.RX)
        both = [TR.amplitude(bufs[rx], self.cp, self.cfg, t_end, brut=True) for rx in TR.RX]
        n = min(len(f) for f, _ in both)
        amps, cleans = [f[-n:] for f, _ in both], [c[-n:] for _, c in both]
        e = TR.C.energy(amps)
        c = len(e) - int(TR.MARGIN_S / TR.C.STEP_S) - TR.C.W // 2
        x = TR.F3.features(amps, cleans, e, c) if self.ck.get("features") == "v3" else TR.C.features(e, c)
        return np.asarray(x, float)

    def step(self):
        """À appeler toutes les TICK_S (0,5 s). -> dict pour le dashboard."""
        TR, bufs = self.TR, self.bufs
        clock = max((b.t[-1] for b in bufs.values() if b.t), default=0)
        fps = [bufs[r].fps(clock) for r in TR.RX]
        wait = {"etat": "analyse", "brut": None, "probs": {}, "kp": None, "demarrage": True, "p_chute": None,
                "evenement": None, "fps": dict(zip(TR.RX, fps))}
        dead = [r for r in TR.RX if time.time() - self.arrival.get(r, 0) > 1.5]   # plus de trames depuis 1,5 s
        if dead:
            self.hist.clear()
            inv = {v: k for k, v in self.rename.items()}
            return dict(wait, raison="signal insuffisant (aucune trame de %s)"
                        % ", ".join("%s [carte %s]" % (r, inv.get(r, "?")) for r in dead))
        if min(bufs[r].span_s() for r in TR.RX) < TR.MIN_S:
            return dict(wait, raison="remplissage du tampon (%d s)" % TR.MIN_S)
        if min(fps) < TR.MIN_FPS:
            return dict(wait, raison="signal insuffisant (%s)" % TR.RX[int(np.argmin(fps))])
        try:
            etat, p = TR.analyse(bufs, self.ck, self.cp, self.cfg)
        except Exception as e:                            # tampon trop troué : on attend la suite
            return dict(wait, raison="analyse impossible (%s)" % e)
        self.hist.append(etat)
        counts = np.bincount(list(self.hist), minlength=len(self.states))
        nom = self.states[int(counts.argmax())]
        posture, event = self.suivi.update(clock / 1000.0, nom, p)
        if event:                                         # apprentissage continu : vecteur jugé par SON modèle
            self.dernier_p = float(p)
            try:
                self.dernier_vecteur = self.vecteur()
            except Exception:
                self.dernier_vecteur = None
        probs = {s: float(counts[i]) / len(self.hist) for i, s in enumerate(self.states)}   # part des votes
        probs["chute"] = float(p)                                                           # P(chute)
        return {"etat": posture, "brut": nom, "probs": probs, "kp": None, "demarrage": False,
                "p_chute": float(p), "evenement": event, "fps": dict(zip(TR.RX, fps))}
