# -*- coding: utf-8 -*-
"""
LOCALISATION EN DIRECT : reçoit le CSI des 4 récepteurs ESP32 (UDP, même code que record_multi.py / direct.py)
et affiche en continu la case A1..D4 où se tient la personne, sa zone Z1..Z4, la confiance et l'état des RX.

  1) Entraînement (une fois, sur les passages ordre1-3 du 07/12 « S au milieu ») -> checkpoints/localisation_direct.joblib
        python -m skeleton.direct_localisation --entrainer [--data <...>/acquisition/data]
  2) Direct (PC connecté au Wi-Fi WISEE_CSI, émetteur S et RX1..RX4 allumés, MÊME montage que l'entraînement) :
        python -m skeleton.direct_localisation
     -> 20 s de CALIBRATION : la zone doit être VIDE (personne dedans), puis la personne entre et se place.
  Sans cartes (vérification) : rejoue une prise enregistrée en UDP local, au rythme réel :
        python -m skeleton.direct_localisation --rejouer <dossier de prise> --sans-calibration

SUIVI LIBRE : aucune consigne, la personne se déplace comme elle veut ; la position (zone, case, top-3) est
affichée en continu, probabilités filtrées par un modèle de déplacement (pas de saut lointain), avec la trace des cases tenues ≥ 1,5 s.
Mesuré (un passage de côté, dès 2 s après l'arrivée sur une case) : zone juste ~75 %, case exacte ~60 %,
erreur moyenne 0,8 case. La ZONE est l'information fiable ; la case est une indication.
Touches : c = recalibrer (vider la zone d'abord : utile si les cases dérivent), q ou Ctrl+C = quitter. Option --journal : enregistre les prédictions dans skeleton/results/direct_localisation_<date>.csv
"""
import argparse
import collections
import csv
import datetime
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from . import localisation as L                     # noqa: E402
from . import localisation_rapport as R             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "checkpoints", "localisation_direct.joblib")
GRID, ZONES, ZONE_OF = R.GRID, R.ZONES, R.ZONE_OF
BUF_S = 8.0               # secondes gardées par RX (pré-traitement sur ce tampon)
STEP_S = 0.5              # une prédiction toutes les 0,5 s
# Filtre de Markov sur la grille : une personne se déplace d'au plus ~1 case/s -> les sauts lointains sont filtrés.
# Mesuré (un passage de côté, flux continu) : sauts >= 2 cases 6,6 -> 3,5 /min, case 60 -> 62 %, zone 75 -> 74 %.
MARKOV_SIGMA = 0.5        # écart-type du déplacement par pas de 0,5 s, en cases
MARKOV_EPS = 0.02         # plancher de vraisemblance (évite de « verrouiller » une case)
_XY = np.array([L.grid_xy(g) for g in GRID])
_T = np.exp(-((_XY[:, None, :] - _XY[None]) ** 2).sum(-1) / (2 * MARKOV_SIGMA ** 2))
_T /= _T.sum(1, keepdims=True)


def markov_step(belief, p):
    """Prédiction (déplacement possible) puis correction par les probabilités du modèle."""
    b = (belief @ _T) * (p + MARKOV_EPS)
    return b / b.sum()
HOLD_S = 1.5              # une case entre dans la trace si elle reste en tête au moins 1,5 s
AGIT = np.arange(4) * L.PER_RX + 1                   # colonnes « agitation » des 4 RX


# --------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------
def movement_score(Xrel):
    """Agitation moyenne des 4 liens, relative à la salle vide (NaN ignorés)."""
    return np.nanmean(Xrel[:, AGIT], 1)


def load_blind(t, camp):
    """Passage à l'aveugle dont la vérité est connue (verite.csv) -> passage d'entraînement (y = vraies cases)."""
    f = os.path.join(t["dir"], "verite.csv")
    if not os.path.exists(f):
        return None
    with open(f, encoding="utf-8") as h:
        ver = {"%02d" % int(r["position"]): r["repere"].strip().upper() for r in csv.DictReader(h)}
    p = R.load_pass(t["dir"], camp, label="position", detail_ok=lambda s: s in ver)
    p["y"] = np.array([ver[v] for v in p["y"]])
    return p


def train(data, campagne, passages, config="", avec_aveugles=False):
    from . import donnees as DN
    camp = DN.resolve(campagne, data)
    passes, still, moving = [], [], []
    T = [t for t in DN.takes(camp) if t["activite"] == "localisation"]
    if passages:
        T = [t for t in T if t["nom"] in passages or os.path.basename(t["ancien_chemin"]) in passages]
    if len(T) < 2:
        raise SystemExit("il faut au moins 2 passages de localisation (16 repères) dans %s" % camp)
    passages = [t["nom"] for t in T]
    for d in [t["dir"] for t in T]:
        p = R.load_pass(d, camp)
        passes.append(p)
        still.append(movement_score(R.normed(p, "vide")))
        P = L.load_take(d)                                  # fenêtres de MARCHE (pour le détecteur de mouvement)
        W = [L.segment_features(P, int(r["debut_ms"]), int(r["fin_ms"])) for r in L.read_labels(d)
             if r["etiquette"] == "marche"]
        W = np.concatenate([w for w in W if len(w)])
        moving.append(movement_score(W - p["ref_vide"]))
        print("  %-30s %d arrêts · référence %s" % (DN.info(d)["nom"], len(set(p["stop"])), ", ".join(p["vides"])))
    if avec_aveugles:                                      # passages à l'aveugle dont la vérité est maintenant connue
        for t in DN.takes(camp):
            if t["activite"] == "positions-aveugle":
                p = load_blind(t, camp)
                if p is not None:
                    passes.append(p)
                    passages.append(t["nom"])
                    print("  %-30s %d arrêts · référence %s (aveugle, vérité connue)"
                          % (t["nom"], len(set(p["stop"])), ", ".join(p["vides"])))

    # configuration : meilleure « normalisation salle vide » en laissant un passage de côté
    res = {}
    cands = [tuple(config.split("/"))] if config else [c for c in R.CONFIGS if c[1] == "vide"]
    for cfg in cands:
        res[cfg] = R.score(*R.lopo(passes, cfg))
    cfg = max(res, key=lambda c: res[c])
    print("  configuration retenue : %s (laisser un passage de côté : exactitude %.0f %%, AUC %.3f)"
          % ("/".join(cfg), 100 * res[cfg][0], res[cfg][1]))
    model = R.fit(passes, cfg)

    # seuil immobile / mouvement : meilleure exactitude équilibrée
    s, m = np.concatenate(still), np.concatenate(moving)
    s, m = s[np.isfinite(s)], m[np.isfinite(m)]
    cands = np.quantile(np.concatenate([s, m]), np.linspace(0.02, 0.98, 97))
    bal = [(np.mean(s < c) + np.mean(m >= c)) / 2 for c in cands]
    thr = float(cands[int(np.argmax(bal))])
    print("  détecteur de mouvement : seuil %.2f · immobile reconnu %.0f %% · marche reconnue %.0f %%"
          % (thr, 100 * np.mean(s < thr), 100 * np.mean(m >= thr)))

    import joblib
    import shutil
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    if os.path.exists(CKPT):                                # garde le modèle précédent
        old = joblib.load(CKPT)
        bak = CKPT.replace(".joblib", "_%s.joblib" % DN.name(DN.resolve(old.get("campagne", "x"), data)
                                                             if old.get("campagne") else "ancien").replace("/", "_"))
        if not os.path.exists(bak):
            shutil.copy(CKPT, bak)
            print("  ancien modèle gardé : %s" % bak)
    ref = np.nanmedian([p["ref_vide"] for p in passes], 0)
    joblib.dump({"model": model, "config": cfg, "reference_secours": ref, "seuil_mouvement": thr,
                 "campagne": campagne, "passages": passages, "vides": passes[0]["vides"],
                 "cv": {"exactitude": res[cfg][0], "auc": res[cfg][1]},
                 "augmentation": dict(R.AUG), "n_vides": R.N_VIDES, "vides_exclus": sorted(R.VIDES_EXCLUS),
                 "date": datetime.datetime.now().isoformat(timespec="seconds")}, CKPT)
    print("-> %s" % CKPT)


# --------------------------------------------------------------------------
# Direct
# --------------------------------------------------------------------------
class Buffers(object):
    """Reçoit les trames de UdpCSI.poll (méthode push) ; garde BUF_S secondes par RX."""

    def __init__(self):
        self.buf = {n: collections.deque() for n in L.cfg.RX_NAMES}

    def push(self, name, t_ms, v):
        d = self.buf[name]
        d.append((t_ms, v))
        while d and d[0][0] < t_ms - BUF_S * 1000:
            d.popleft()

    def now_ms(self):
        """Dernier horodatage reçu (ms, horloge ESP calée sur le PC)."""
        last = [q[-1][0] for q in self.buf.values() if q]
        return int(max(last)) if last else None

    def features(self):
        """Fenêtre des 2 dernières secondes (horloge commune = la plus ancienne « dernière trame » des RX actifs)."""
        live = {n: q for n, q in self.buf.items() if len(q) >= L.MIN_SAMPLES}
        if not live:
            return None, 0
        t_end = min(q[-1][0] for q in live.values())
        P = {}
        for n, q in live.items():
            ts = np.array([a for a, _ in q], float)
            raw = np.stack([b for _, b in q]).astype(float)
            r = L.prep_rx(ts, raw)
            if r is not None:
                P[n] = r
        if not P:
            return None, 0
        return L.window_features(P, t_end - L.WIN_S * 1000, t_end), len(P)


class LocTracker(object):
    """Localisation en flux, pour le dashboard : calibration « salle vide », puis case / zone filtrées (Markov).
    push(rx, t_ms, v) reçoit les trames ; step() toutes les STEP_S secondes -> dict d'état."""

    def __init__(self, path=CKPT, calibration_s=20.0, ref=None):
        import joblib
        B = joblib.load(path)
        self.model, self.feats, self.thr = B["model"], B["config"][0], B["seuil_mouvement"]
        self.info = {"modele": "/".join(B["config"]), "passages": B["passages"], "cv": B.get("cv")}
        self.fallback_ref = B["reference_secours"]
        self.calibration_s = calibration_s
        self.bufs = Buffers()
        self.ref = ref
        self.recalibrer()
        if ref is not None:
            self.ref = ref

    def recalibrer(self):
        self.ref, self.calib, self.calib_t0 = None, [], None
        self.belief = np.full(16, 1 / 16)
        self.trace, self.cand, self.last = [], (None, 0.0), None

    def push(self, rx, t_ms, v):
        self.bufs.push(rx, t_ms, v)

    def step(self, now_s, present=True):
        x, n_rx = self.bufs.features()
        if x is None:
            return {"etat": "attente"}
        if self.ref is None:
            if self.calib_t0 is None:
                self.calib_t0 = now_s + 2.0
            if now_s >= self.calib_t0:
                self.calib.append(x)
            left = self.calib_t0 + self.calibration_s - now_s
            if left <= 0:
                self.ref = np.nanmedian(self.calib, 0)
            return {"etat": "calibration", "reste_s": round(max(left, 0), 1), "mesures": len(self.calib), "rx": n_rx}
        xr = (x - self.ref)[None]
        mv = float(movement_score(xr)[0])
        p = R.proba16(self.model, L.select(xr, self.feats))[0]
        if present:
            self.belief = markov_step(self.belief, p)
        ps = self.belief
        pz = R.zone_proba(ps[None])[0]
        best = GRID[int(ps.argmax())]
        if best != self.cand[0]:
            self.cand = (best, now_s)
        if present and best != self.last and now_s - self.cand[1] >= HOLD_S:
            self.last = best
            self.trace = (self.trace + [best])[-12:]
        return {"etat": "ok" if present else "absent", "case": best, "confiance": round(float(ps.max()), 3),
                "zone": ZONES[int(pz.argmax())], "confiance_zone": round(float(pz.max()), 3),
                "probas": [round(float(v), 3) for v in ps], "grille": GRID,
                "en_mouvement": bool(np.isfinite(mv) and mv >= self.thr), "trace": self.trace, "rx": n_rx}


def diagnostic(d):
    """Niveau reçu par RX (dB) et ressemblance avec l'entraînement, pour une session enregistrée."""
    import joblib
    B = joblib.load(CKPT)
    feats = B["config"][0]
    rows = L.read_labels(d)
    P = L.load_take(d)
    print("Session %s : RX présents %s" % (d, ", ".join(sorted(P))))
    for n, (t, C, _) in sorted(P.items()):
        print("  %s : %.0f trames/s après rééchantillonnage, durée %.0f s" % (n, len(t) / max((t[-1] - t[0]) / 1000, 1),
                                                                            (t[-1] - t[0]) / 1000))
    ref_train = B["reference_secours"]
    lv = np.arange(4) * L.PER_RX
    seg = {}
    for r in rows:
        W = L.segment_features(P, int(r["debut_ms"]) + 2000, int(r["fin_ms"]) - 1000)
        if len(W):
            seg.setdefault(r["etiquette"], []).append(W)
    seg = {k: np.concatenate(v) for k, v in seg.items()}
    print("\nNiveau reçu par RX, en dB, relatif à la salle vide de l'ENTRAÎNEMENT (vide_009-011) :")
    print("  %-8s" % "" + "".join("%8s" % n for n in L.cfg.RX_NAMES))
    for k, W in seg.items():
        print("  %-8s" % k + "".join("%8.1f" % v for v in np.nanmedian(W[:, lv], 0) - ref_train[lv]))
    if "vide" in seg:
        ref = np.nanmedian(seg["vide"], 0)
        print("  -> écart de la calibration du jour à celle de l'entraînement : %s dB"
              % " / ".join("%+.1f" % v for v in (ref - ref_train)[lv]))
        for k, W in seg.items():
            if k == "vide":
                continue
            X = W - ref
            pr = R.proba16(B["model"], L.select(X, feats))
            print("\n  segment « %s » (relatif à la calibration du jour) :" % k)
            print("    niveau médian par RX (dB) : %s   (entraînement, personne présente : typiquement -6..+2)"
                  % " / ".join("%+.1f" % v for v in np.nanmedian(X[:, lv], 0)))
            print("    agitation médiane : %.2f (seuil mouvement %.2f)" % (np.nanmedian(movement_score(X)),
                                                                        B["seuil_mouvement"]))
            print("    confiance médiane du modèle : %.2f · cases : %s" % (
                np.median(pr.max(1)), ", ".join("%s %d" % kv for kv in
                                                collections.Counter(np.array(GRID)[pr.argmax(1)]).most_common(5))))


def grid_lines(probs, best, moving):
    """Grille 4×4 en texte (A4 en haut à gauche, comme la salle : RX2 haut-gauche, RX3 haut-droite)."""
    out = ["   RX2 ┌──────┬──────┬──────┬──────┐ RX3"]
    for j in range(3, -1, -1):
        row = []
        for i, c in enumerate("ABCD"):
            r = "%s%d" % (c, j + 1)
            p = probs[GRID.index(r)] if probs is not None else 0.0
            cell = "%s %2d" % (r, round(100 * p)) if probs is not None else " %s  " % r
            if r == best and not moving:
                row.append("\x1b[1;30;43m%s\x1b[0m" % cell.center(6))
            elif p >= 0.15:
                row.append("\x1b[1m%s\x1b[0m" % cell.center(6))
            else:
                row.append("\x1b[2m%s\x1b[0m" % cell.center(6))
        out.append("    %d  │" % (j + 1) + "│".join(row) + "│")
        out.append(("       ├──────┼──────┼──────┼──────┤" if j else "   RX1 └──────┴──────┴──────┴──────┘ RX4"))
    out.append("          A      B      C      D        (%% = probabilité ; S au centre)")
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrainer", action="store_true", help="entraîne et enregistre le modèle, puis quitte")
    ap.add_argument("--data", default=L.DATA)
    ap.add_argument("--campagne", default="CLASSE_2026-12-07_S_milieu")
    ap.add_argument("--passages", nargs="*", default=[],
                    help="passages 16 repères (« ordre1_001 » = sujet P1, ou « P2/ordre4_001 ») ; défaut : tous ceux de la campagne")
    ap.add_argument("--udp", type=int, default=5005, help="port UDP (défaut 5005)")
    ap.add_argument("--calibration", type=float, default=20.0, metavar="S",
                    help="secondes de salle VIDE au démarrage pour la référence du jour (défaut 20)")
    ap.add_argument("--sans-calibration", action="store_true",
                    help="utilise la référence salle vide de l'entraînement (vide_009-011) : moins fiable si les "
                         "cartes ont redémarré depuis")
    ap.add_argument("--rejouer", metavar="DOSSIER", help="sans cartes : rejoue une prise enregistrée en UDP local")
    ap.add_argument("--simple", action="store_true", help="une ligne par prédiction (sans rafraîchir l'écran)")
    ap.add_argument("--journal", action="store_true", help="enregistre les prédictions dans skeleton/results/")
    ap.add_argument("--enregistrer", action="store_true",
                    help="enregistre aussi le CSI brut (RX1..RX4.csv + labels.csv : calibration « vide », puis « libre ») "
                         "dans skeleton/results/direct_<date>/, pour diagnostic hors ligne")
    ap.add_argument("--diagnostic", metavar="DOSSIER",
                    help="compare une session --enregistrer (ou toute prise) aux données d'entraînement, puis quitte")
    ap.add_argument("--config", default="", help="entraînement : config imposée (ex. complet/vide/logreg)")
    ap.add_argument("--augmenter", type=int, default=0, help="entraînement : copies décalées par passage")
    ap.add_argument("--decalage-db", type=float, default=2.0)
    ap.add_argument("--n-vides", type=int, default=3, help="entraînement : prises vides de référence par passage")
    ap.add_argument("--vides-exclus", default="", help="entraînement : prises vides à ignorer (ex. vide_002,vide_003)")
    ap.add_argument("--avec-aveugles", action="store_true",
                    help="entraînement : ajoute les passages à l'aveugle dont verite.csv existe")
    a = ap.parse_args()
    R.AUG.update(n=a.augmenter, db=a.decalage_db)
    R.N_VIDES = a.n_vides
    R.VIDES_EXCLUS.update(v.strip() for v in a.vides_exclus.split(",") if v.strip())

    if a.diagnostic:
        diagnostic(a.diagnostic)
        return
    if a.entrainer:
        print("Entraînement sur %s :" % a.campagne)
        train(a.data, a.campagne, list(a.passages), a.config, a.avec_aveugles)
        return
    if not os.path.exists(CKPT):
        raise SystemExit("pas de modèle : lancer d'abord  python -m skeleton.direct_localisation --entrainer")

    import joblib
    from .direct import DEFAULT_MAP, DEMO_MAP, DemoSender, UdpCSI
    B = joblib.load(CKPT)
    model, (feats, _, mname), thr = B["model"], B["config"], B["seuil_mouvement"]

    demo = None
    if a.rejouer:
        demo = DemoSender(a.udp, None, None, None, replay_dir=a.rejouer)
        names = DEMO_MAP
    else:
        names = DEFAULT_MAP
    try:
        src = UdpCSI(a.udp, names)
    except OSError as e:
        raise SystemExit("Port UDP %d indisponible (%s) : un autre script écoute déjà (viewer, record_multi, direct) ?"
                         % (a.udp, e))
    bufs = Buffers()
    if demo:
        demo.start()

    os.system("")                                        # active les couleurs ANSI dans la console Windows
    ref = B["reference_secours"] if a.sans_calibration else None
    calib, calib_start = [], None
    belief = np.full(16, 1 / 16)                         # croyance du filtre de Markov
    changes = collections.deque(maxlen=8)
    trace = collections.deque(maxlen=12)
    cand = (None, 0.0)
    last_rep, t0 = None, time.time()
    try:
        import msvcrt                                    # touche « c » : recalibrer (Windows)
    except ImportError:
        msvcrt = None
    jw = None
    writers, rec_files, rec_dir, segs = None, [], None, []           # --enregistrer
    if a.enregistrer:
        rec_dir = os.path.join(HERE, "..", "acquisition", "data", datetime.datetime.now().strftime("DIRECT_%Y-%m-%d"),
                               "direct_%s" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(rec_dir, exist_ok=True)
        writers = {}
        for n in L.cfg.RX_NAMES:
            f = open(os.path.join(rec_dir, n + ".csv"), "w", newline="", encoding="utf-8")
            rec_files.append(f)
            writers[n] = csv.writer(f)
    cal_ms = [None, None]
    if a.journal:
        jp = os.path.join(HERE, "results", "direct_localisation_%s.csv" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        jf = open(jp, "w", newline="", encoding="utf-8")
        jw = csv.writer(jf)
        jw.writerow(["t_s", "repere", "confiance", "zone", "confiance_zone", "mouvement", "en_mouvement", "verite",
                     "RX1_trs", "RX2_trs", "RX3_trs", "RX4_trs"])

    try:
        while True:
            time.sleep(STEP_S)
            src.poll(bufs, writers)
            now = time.time() - t0
            while msvcrt is not None and msvcrt.kbhit():
                k = msvcrt.getwch().lower()
                if k == "c":                                             # nouvelle calibration salle vide
                    ref, calib, calib_start = None, [], None
                    belief = np.full(16, 1 / 16)
                    if cal_ms[0] is not None:
                        segs.append(("vide", cal_ms[0], cal_ms[1]))
                        segs.append(("libre", cal_ms[1], bufs.now_ms()))
                    cal_ms = [None, None]
                    changes.appendleft("%5.0f s  recalibration demandée : vider la zone" % now)
                elif k == "q":
                    raise KeyboardInterrupt
            rates = src.rates()
            x, n_rx = bufs.features()
            truth = ""
            if demo is not None and demo.t_start is not None:
                truth = "%s %s" % (demo.truth_at(time.time() - demo.t_start) or "", demo.detail_at(time.time() - demo.t_start))
                if demo.done.is_set():
                    print("\nfin de la prise rejouée")
                    break

            status = "RX : " + "  ".join("%s %3d tr/s" % (n, rates.get(n, 0)) for n in L.cfg.RX_NAMES)
            lines = ["\x1b[1mLOCALISATION EN DIRECT\x1b[0m  · modèle %s (%s, %d passages) · %s · %.0f s"
                     % (mname, feats, len(B["passages"]), "REJOUE " + os.path.basename(a.rejouer.rstrip("/\\"))
                        if a.rejouer else "port UDP %d" % a.udp, now), status, ""]

            if x is None:
                lines += ["En attente des trames UDP ...",
                          "Vérifier : PC connecté au Wi-Fi WISEE_CSI, émetteur S et RX1..RX4 allumés, pare-feu UDP %d."
                          % a.udp]
            elif ref is None:                                            # calibration salle vide
                if calib_start is None:
                    calib_start = now + 2.0                              # laisse le tampon se remplir
                if now >= calib_start:
                    calib.append(x)
                    if cal_ms[0] is None:
                        cal_ms[0] = bufs.now_ms() - int(L.WIN_S * 1000)
                left = calib_start + a.calibration - now
                lines += ["\x1b[1;33mCALIBRATION : la zone doit rester VIDE encore %.0f s\x1b[0m (%d mesures, %d RX)"
                          % (max(left, 0), len(calib), n_rx)]
                if left <= 0:
                    ref = np.nanmedian(calib, 0)
                    cal_ms[1] = bufs.now_ms()
                    changes.appendleft("%5.0f s  calibration terminée (%d mesures) : la personne peut entrer"
                                       % (now, len(calib)))
            else:
                xr = (x - ref)[None]
                mv = float(movement_score(xr)[0])
                moving = bool(np.isfinite(mv) and mv >= thr)
                p = R.proba16(model, L.select(xr, feats))[0]
                belief = markov_step(belief, p)                          # suivi continu : jamais de blocage
                ps = belief
                pz = R.zone_proba(ps[None])[0]
                best = GRID[int(ps.argmax())]
                zone = ZONES[int(pz.argmax())]
                o = np.argsort(-ps)[:3]
                # trace : une case n'entre dans l'historique que si elle reste en tête pendant HOLD_S
                if best != cand[0]:
                    cand = (best, now)
                if best != last_rep and now - cand[1] >= HOLD_S:
                    changes.appendleft("%5.0f s  -> %s (zone %s)%s" % (now, best, zone,
                                                                     ("   [vérité : %s]" % truth) if truth else ""))
                    last_rep = best
                    trace.append(best)
                head = ("\x1b[1;30;43m ZONE %s \x1b[0m %.0f %%    \x1b[1mcase %s\x1b[0m %.0f %%    top-3 : %s    %s"
                        % (zone, 100 * pz.max(), best, 100 * ps.max(),
                           "  ".join("%s %.0f%%" % (GRID[j], 100 * ps[j]) for j in o),
                           "\x1b[35men mouvement\x1b[0m" if moving else "\x1b[2mimmobile\x1b[0m"))
                lines += [head] + ([("vérité (prise rejouée) : %s" % truth)] if truth else []) + [""]
                lines += grid_lines(ps, best, False)
                lines += ["", "Trace (cases tenues ≥ %.0f s) : %s" % (HOLD_S, " → ".join(trace))]
                if jw is not None:
                    jw.writerow([round(now, 1), best, round(float(ps.max()), 3), ZONES[int(pz.argmax())],
                                 round(float(pz.max()), 3), round(mv, 3), int(moving), truth]
                                + [rates.get(n, 0) for n in L.cfg.RX_NAMES])
                if a.simple:
                    print("%6.1f s  zone %s %3.0f%%  case %s %3.0f%%  %s" % (
                        now, zone, 100 * pz.max(), best, 100 * ps.max(), "mouvement" if moving else "immobile") + (
                        "   [vérité : %s]" % truth if truth else ""))
                    continue

            if a.simple:
                if x is None or ref is None:
                    print("%6.1f s  %s" % (now, lines[3] if len(lines) > 3 else ""))
                continue
            lines += ["", "\x1b[2mHistorique :\x1b[0m"] + list(changes) + ["", "\x1b[2mCtrl+C pour quitter\x1b[0m"]
            sys.stdout.write("\x1b[H\x1b[J" + "\n".join(lines) + "\n")
            sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if rec_dir:
            for f in rec_files:
                f.close()
            if cal_ms[0] is not None:
                segs.append(("vide", cal_ms[0], cal_ms[1] or bufs.now_ms()))
                if cal_ms[1]:
                    segs.append(("libre", cal_ms[1], bufs.now_ms()))
            with open(os.path.join(rec_dir, "labels.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["debut_ms", "fin_ms", "debut_s", "fin_s", "etiquette", "detail"])
                t00 = segs[0][1] if segs else 0
                for e, s0, s1 in segs:
                    if s0 is not None and s1 is not None:
                        w.writerow([s0, s1, round((s0 - t00) / 1000, 1), round((s1 - t00) / 1000, 1), e, ""])
            print("CSI brut ->", rec_dir)
        if jw is not None:
            jf.close()
            print("journal ->", jp)


if __name__ == "__main__":
    main()
