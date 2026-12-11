# -*- coding: utf-8 -*-
"""
DASHBOARD DE TEST EN DIRECT : posture (SkeletonTCN) + localisation (case A1..D4 / zone Z1..Z4) sur une seule page.

Reçoit le CSI des 4 récepteurs ESP32 (UDP 5005, RX1..RX4 = 192.168.4.201..204, même code que record_multi.py),
fait tourner les deux modèles en parallèle et pousse l'état à la page toutes les 0,25 s :
  - posture : état (vide / debout / assis / marche / chute / au sol), probabilités, squelette, alerte chute ;
  - localisation : 20 s de calibration « salle vide » au démarrage, puis case et zone en continu
    (filtre de déplacement : pas de saut lointain) ; masquée quand la posture dit « vide » ;
  - état des 4 RX (trames/s), chronologie des 60 dernières secondes, journal.

    python -m skeleton.dashboard_direct                        # vrais ESP32 -> http://127.0.0.1:8766
    python -m skeleton.dashboard_direct --enregistrer          # + CSI brut dans acquisition/data/DIRECT_<date>/dashboard_<heure>/
    python -m skeleton.dashboard_direct --rejouer <prise> --sans-calibration      # sans cartes (vérification)

Alerte chute : détection en deux étapes (checkpoints/chute2.joblib, python -m skeleton.chute2 train) si elle existe.
Modèle de posture : checkpoints/skeleton_tcn_posture.pt (affiné sur la campagne « S au milieu »,
python -m skeleton.posture_rapport) s'il existe, sinon skeleton_tcn.pt. Localisation : localisation_direct.joblib.
"""
import argparse
import collections
import csv
import datetime
import json
import os
import sys
import threading
import time
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse


warnings.filterwarnings("ignore")

from . import config as cfg                                        # noqa: E402
from .chute2 import CKPT as FALL_CKPT, LiveFall                    # noqa: E402
from .direct_localisation import CKPT as LOC_CKPT, LocTracker      # noqa: E402
from .infer import DEFAULT_CKPT, load_model                        # noqa: E402
from .live import LiveClassifier                                   # noqa: E402
from .localisation_jeremy import JeremyLoc                          # noqa: E402
from .posture_maxime import CKPT as MAXIME_CKPT, MaximePosture     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "viewer_static", "direct.html")
PAGE_SIMPLE = os.path.join(HERE, "viewer_static", "posture.html")   # --simple : posture seule
PAGE_SOINS = os.path.join(HERE, "viewer_static", "soins.html")      # --soins : page pour soignants (vidéo)
POSTURE_CKPT = os.path.join(HERE, "checkpoints", "skeleton_tcn_posture.pt")
HIST_S = 60.0
ALERT_HOLD_S = 30.0            # l'alerte chute reste affichée 30 s


class Tee(object):
    """UdpCSI.poll pousse chaque trame dans les deux modèles."""

    def __init__(self, *targets):
        self.targets = targets

    def push(self, rx, t_ms, v):
        for t in self.targets:
            t.push(rx, t_ms, v)


class Engine(object):
    def __init__(self, a):
        self.t0 = time.time()
        self.simple = getattr(a, "simple", False)
        self.soins = getattr(a, "soins", False)
        from .direct import DEFAULT_MAP, DEMO_MAP, DemoSender, UdpCSI
        # posture + chute : modèle de Maxime (modele_chute_v2, non modifié) par défaut s'il est présent
        self.mx = (MaximePosture(seuil=a.seuil_chute, ipmap=a.map_maxime, source_map=DEFAULT_MAP)
                   if a.posture == "maxime" else None)
        if self.mx is None:
            self.ckpt = a.ckpt or (POSTURE_CKPT if os.path.exists(POSTURE_CKPT) else DEFAULT_CKPT)
            self.model = load_model(self.ckpt)
            self.clf = LiveClassifier(self.model)
        else:
            self.clf = None
        if a.loc == "jeremy":
            self.loc = JeremyLoc(a.loc_campagne, a.loc_passages or None)
        else:
            self.loc = LocTracker(LOC_CKPT, calibration_s=a.calibration)
        if a.sans_calibration and a.loc != "jeremy":
            self.loc.ref = self.loc.fallback_ref
        # chute en deux étapes (skeleton/chute2.py) : remplace l'alerte de la posture si le modèle existe
        self.fall = (LiveFall(FALL_CKPT) if self.mx is None and os.path.exists(FALL_CKPT) and not a.alerte_posture
                     else None)
        if self.fall is not None and not a.sans_calibration:
            self.fall.recalibrer(use_training=False)              # bruit de référence = calibration du jour
        self.fall_alert_t = None
        self.confirmer_s = getattr(a, "confirmer_immobile", 0) or 0
        self.candidat = None                       # (t, p) : pic de P(chute) en attente de confirmation
        self.demo = DemoSender(a.udp, None, None, None, replay_dir=a.rejouer) if a.rejouer else None
        self.src = UdpCSI(a.udp, DEMO_MAP if self.demo else DEFAULT_MAP)
        self.source = ("rejeu de " + os.path.basename(a.rejouer.rstrip("/\\"))) if a.rejouer else "ESP32 (UDP %d)" % a.udp
        self.lock = threading.Lock()
        self.snapshot = {"type": "attente"}
        self.events = collections.deque(maxlen=40)      # affichage
        self.all_events = []                             # journal complet
        self.hist = collections.deque()
        self.recal = threading.Event()
        self.stop = threading.Event()
        self.writers, self.files, self.rec_dir = None, [], None
        if a.enregistrer:
            self.rec_dir = os.path.join(HERE, "..", "acquisition", "data", datetime.datetime.now().strftime("DIRECT_%Y-%m-%d"),
                                        "dashboard_%s" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
            os.makedirs(self.rec_dir, exist_ok=True)
            self.writers = {}
            for n in cfg.RX_NAMES:
                f = open(os.path.join(self.rec_dir, n + ".csv"), "w", newline="", encoding="utf-8")
                self.files.append(f)
                self.writers[n] = csv.writer(f)
        self.info = {"posture_modele": self.mx.nom if self.mx else os.path.basename(self.ckpt),
                     "loc_modele": self.loc.info["modele"],
                     "chute_modele": ("modèle de Maxime, P(chute) ≥ %.2f · %s" % (self.mx.seuil, self.mx.map_txt)) if self.mx
                     else ("deux étapes, seuil %.2f" % self.fall.th) if self.fall else "posture (continu)",
                     "loc_cv": self.loc.info.get("cv"), "source": self.source, "groupes": self.mx.groups if self.mx else cfg.GROUPS,
                     "rx": cfg.RX_NAMES, "enregistrement": self.rec_dir, "hist_s": HIST_S}

    def event(self, t, kind, text):
        e = {"t": round(t, 1), "type": kind, "texte": text,
             "heure": datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]}
        self.events.appendleft(e)
        self.all_events.append(e)
        if self.rec_dir:                    # journal COMPLET écrit au fil de l'eau (survit à une fenêtre fermée)
            with open(os.path.join(self.rec_dir, "evenements.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def run(self):
        tee = Tee(*[m for m in (self.clf, self.mx, self.loc, self.fall) if m is not None])
        if self.demo:
            self.demo.start()
        t0 = self.t0 = time.time()
        last_post = last_loc = 0.0
        post, loc = None, {"etat": "attente"}
        loc_state = None
        while not self.stop.is_set():
            time.sleep(0.05)
            self.src.poll(tee, self.writers)
            now = time.time()
            t = now - t0
            if self.recal.is_set():
                self.recal.clear()
                self.loc.recalibrer()
                if self.fall is not None:
                    self.fall.recalibrer(use_training=False)
                self.event(t, "info", "recalibration rapide : 15 s immobile sur A1, A4, D4 puis D1 (suivre l'écran)"
                           if isinstance(self.loc, JeremyLoc) else "recalibration de la localisation : vider la zone")
            if self.mx is not None and now - last_post >= 0.5:      # modèle de Maxime : une analyse / 0,5 s
                last_post = now
                r = self.mx.step()
                if r["evenement"] and self.confirmer_s > 0:
                    # confirmation : après une chute la personne reste au sol, immobile ; en marchant, non
                    self.candidat = (t, r["p_chute"], t)
                    self.event(t, "info", "pic P(chute) = %.2f : attente de %.0f s d'immobilité pour confirmer"
                               % (r["p_chute"], self.confirmer_s))
                elif r["evenement"]:
                    self.fall_alert_t = t
                    self.event(t, "chute", "ALERTE CHUTE (modèle de Maxime, P(chute) = %.2f, chute ~5 s avant)"
                               % r["p_chute"])
                if self.candidat is not None and not r["evenement"]:
                    tc, pc, t_imm = self.candidat
                    if r.get("brut") != "immobile":
                        t_imm = t                                  # l'immobilité doit être continue
                    if t - t_imm >= self.confirmer_s:
                        self.candidat = None
                        self.fall_alert_t = t
                        self.event(t, "chute", "ALERTE CHUTE (modèle de Maxime, P(chute) = %.2f à %.1f s, confirmée "
                                   "par %.0f s d'immobilité)" % (pc, tc, self.confirmer_s))
                    elif t - tc > self.confirmer_s + 10:
                        self.candidat = None
                        self.event(t, "info", "pic P(chute) de %.1f s écarté : pas d'immobilité ensuite" % tc)
                    else:
                        self.candidat = (tc, pc, t_imm)
                elif post is not None and r["etat"] != post["etat"]:
                    self.event(t, "posture", "%s → %s" % (post["etat"], r["etat"]) if r["etat"] != "analyse"
                               else "posture : %s" % r.get("raison", "analyse"))
                post = r
            elif self.mx is None and now - last_post >= 0.1:
                last_post = now
                r = self.clf.step(int(now * 1000))
                if r is not None:
                    post = r
                    ev = r["evenement"]
                    if ev and ev["type"] == "alerte_chute":
                        if self.fall is None:
                            self.event(t, "chute", "ALERTE CHUTE (depuis %s)" % ev["de"])
                        else:
                            self.event(t, "posture", "posture : chute ? (depuis %s) — alerte confiée aux deux étapes" % ev["de"])
                    elif ev:
                        self.event(t, "posture", "%s → %s" % (ev["de"], ev["vers"]))
            if now - last_loc >= 0.5:
                last_loc = now
                present = post is None or post["etat"] not in ("vide",)
                was_cal = self.loc.ref is None
                if self.fall is not None:
                    fr = self.fall.step(calibrating=was_cal)
                    if fr.get("alerte"):
                        self.fall_alert_t = t
                        self.event(t, "chute", "ALERTE CHUTE (deux étapes, probabilité %.2f)" % fr["alerte"]["proba"])
                loc = self.loc.step(t, present=present)
                if isinstance(self.loc, JeremyLoc):
                    bad = sorted(rx for rx, v in (loc.get("rssi_ecart") or {}).items() if v is not None and abs(v) > 3)
                    if bad and bad != getattr(self, "_rssi_bad", None):
                        self.event(t, "info", "ATTENTION : RSSI de %s à plus de 3 dB de la calibration -> montage "
                                   "changé ? refaire une calibration (ou recalibration rapide)" % ", ".join(bad))
                    self._rssi_bad = bad
                    if loc.get("correction") and loc["correction"] != getattr(self, "_corr", None):
                        self.event(t, "info", "recalibration rapide : %s" % loc["correction"])
                    self._corr = loc.get("correction")
                if was_cal and self.loc.ref is not None:
                    self.event(t, "info", "calibration terminée : la personne peut entrer")
                if loc.get("etat") == "ok" and loc["case"] != loc_state and loc["trace"] and loc["trace"][-1] == loc["case"]:
                    loc_state = loc["case"]
                    self.event(t, "loc", "case %s (zone %s)" % (loc["case"], loc["zone"]))
                if post is not None and post["etat"] != "analyse":
                    self.hist.append((round(t, 1), post["etat"], loc.get("zone") if loc.get("etat") == "ok" else None))
                    while self.hist and self.hist[0][0] < t - HIST_S:
                        self.hist.popleft()
            truth = ""
            if self.demo is not None and self.demo.t_start is not None:
                td = now - self.demo.t_start
                truth = ("%s %s" % (self.demo.truth_at(td) or "", self.demo.detail_at(td))).strip()
                if self.demo.done.is_set() and "fin" not in self.snapshot:
                    self.event(t, "info", "fin de la prise rejouée")
            with self.lock:
                self.snapshot = {"type": "etat", "t": round(t, 1), "trames_s": self.src.rates(),
                                 "posture": None if post is None else dict({k: post[k] for k in ("etat", "brut", "probs", "kp", "demarrage")},
                                                                           p_chute=post.get("p_chute"), raison=post.get("raison")),
                                 "alerte": (self.fall_alert_t is not None and t - self.fall_alert_t < self.mx.chute_s) if self.mx
                                 else (self.fall_alert_t is not None and t - self.fall_alert_t < ALERT_HOLD_S) if self.fall
                                 else bool(post and post["etat"] in ("chute", "au_sol") and self.clf.fall_t is not None),
                                 "loc": loc, "evenements": list(self.events), "hist": list(self.hist), "verite": truth,
                                 "fin": bool(self.demo and self.demo.done.is_set())}

    def close(self):
        self.stop.set()
        self.src.close()
        for f in self.files:
            f.close()
        if self.rec_dir:
            with open(os.path.join(self.rec_dir, "evenements.json"), "w", encoding="utf-8") as f:
                json.dump(self.all_events, f, indent=1, ensure_ascii=False)
            print("CSI brut ->", self.rec_dir)


def make_handler(engine):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            b = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html", "/simple", "/soins", "/technique"):
                page = {"/technique": PAGE, "/soins": PAGE_SOINS, "/simple": PAGE_SIMPLE}.get(
                    u.path, PAGE_SOINS if engine.soins else PAGE_SIMPLE if engine.simple else PAGE)
                with open(page, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/api/info":
                return self._send(200, json.dumps(engine.info, ensure_ascii=False))
            if u.path == "/api/etat":
                with engine.lock:
                    return self._send(200, json.dumps(engine.snapshot, ensure_ascii=False))
            if u.path == "/api/flux":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while not engine.stop.is_set():
                        with engine.lock:
                            s = json.dumps(engine.snapshot, ensure_ascii=False)
                        self.wfile.write(("data: %s\n\n" % s).encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.25)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return
            self._send(404, json.dumps({"error": "introuvable"}))

        def do_POST(self):
            if urlparse(self.path).path == "/api/marquer":           # vraie chute signalée par un observateur
                t = time.time() - engine.t0
                with engine.lock:
                    engine.event(t, "verite", "VRAIE CHUTE signalée par l'observateur")
                return self._send(200, json.dumps({"ok": True}))
            if urlparse(self.path).path == "/api/vu":                # page soins : alerte prise en charge
                t = time.time() - engine.t0
                with engine.lock:
                    engine.event(t, "vu", "alerte chute prise en charge (bouton Vu)")
                return self._send(200, json.dumps({"ok": True}))
            if urlparse(self.path).path == "/api/recalibrer":
                engine.recal.set()
                return self._send(200, json.dumps({"ok": True}))
            self._send(404, json.dumps({"error": "introuvable"}))
    return H


def options(ap, port=8766):
    """Options communes au dashboard direct et à la version base de données (inference_bdd)."""
    ap.add_argument("--port", type=int, default=port, help="port de la page (défaut %d)" % port)
    ap.add_argument("--udp", type=int, default=5005)
    ap.add_argument("--ckpt", default=None, help="modèle de posture (défaut : skeleton_tcn_posture.pt s'il existe)")
    ap.add_argument("--calibration", type=float, default=20.0, help="secondes de salle vide pour la localisation")
    ap.add_argument("--sans-calibration", action="store_true",
                    help="localisation : référence salle vide de l'entraînement (pour --rejouer)")
    ap.add_argument("--rejouer", metavar="DOSSIER", help="sans cartes : rejoue une prise enregistrée en UDP local")
    ap.add_argument("--enregistrer", action="store_true", help="enregistre le CSI brut + les événements")
    ap.add_argument("--posture", choices=["maxime", "tcn"], default="maxime" if os.path.exists(MAXIME_CKPT) else "tcn",
                    help="modèle de posture/chute : maxime (modele_chute_v2, défaut s'il est présent) ou tcn (ancien)")
    ap.add_argument("--loc", choices=["jeremy", "nous"], default="jeremy",
                    help="localisation : jeremy (LDA de interface/direct.py, défaut) ou nous (méthode D, checkpoint)")
    ap.add_argument("--loc-campagne", default="auto",
                    help="localisation jeremy : séance de calibration (dossier CLASSE_* de acquisition/data) ; "
                         "auto = celle dont le dernier passage « ordre » complet est le plus récent")
    ap.add_argument("--loc-passages", nargs="*", default=[],
                    help="localisation jeremy : passages « ordre » à utiliser (défaut : tous ceux de la séance)")
    ap.add_argument("--map-maxime", nargs=4, default=None, metavar="IP=RX",
                    help="correspondance IP -> RX vue par le modèle de Maxime (défaut : la sienne depuis l'échange "
                         "RX1<->RX3 : 192.168.4.203=RX1 .202=RX2 .201=RX3 .204=RX4) ; la localisation garde les noms par IP")
    ap.add_argument("--seuil-chute", type=float, default=None,
                    help="modèle de Maxime : seuil de P(chute) (défaut : celui enregistré dans le modèle)")
    ap.add_argument("--confirmer-immobile", type=float, default=0, metavar="S",
                    help="modèle de Maxime : n'alerter que si le pic de P(chute) est suivi de S secondes d'immobilité "
                         "continue (dans les S+10 s) ; 0 = alerte immédiate (défaut). Règle ajoutée le 11/12, non évaluée")
    ap.add_argument("--alerte-posture", action="store_true",
                    help="alerte chute par le modèle de posture (ancien comportement) au lieu de chute2.joblib")
    ap.add_argument("--sans-navigateur", action="store_true")
    ap.add_argument("--simple", action="store_true",
                    help="page ultra simple : posture seule (pièce vide / immobile / en mouvement), sans alerte")
    ap.add_argument("--soins", action="store_true",
                    help="page pour soignants : état, case A1-D4, alerte chute avec bouton Vu, journal depuis le lancement "
                         "(page technique toujours sur /technique)")
    return ap


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = options(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    a = ap.parse_args()

    try:
        engine = Engine(a)
    except OSError as e:
        raise SystemExit("Port UDP %d indisponible (%s) : un autre script écoute déjà (viewer, record_multi, direct) ?"
                         % (a.udp, e))
    threading.Thread(target=engine.run, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(engine))
    srv.daemon_threads = True
    url = "http://127.0.0.1:%d" % a.port
    print("Dashboard de test en direct -> %s   (posture : %s · localisation : %s · source : %s)"
          % (url, engine.info["posture_modele"], engine.info["loc_modele"], engine.source))
    print("Ctrl+C pour arrêter.")
    if not a.sans_navigateur:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
        srv.server_close()


if __name__ == "__main__":
    main()
