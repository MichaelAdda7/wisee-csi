# -*- coding: utf-8 -*-
"""
DÉTECTION DE CHUTE EN DEUX ÉTAPES (principe de SiFall, SenSys 2022 : on ne juge que les ÉVÉNEMENTS, pas chaque instant).

  1) Déclencheur : pic de mouvement visible sur au moins 2 récepteurs sur 4 (signal pré-traité par csi_preprocess,
     énergie dans la bande 0,3–10 Hz rapportée au bruit de la salle vide de la campagne).
  2) Classement de l'événement, uniquement autour du pic : intensité et durée du mouvement, immobilité qui suit,
     changement DURABLE du niveau reçu par chaque récepteur (corps au sol ≠ corps debout / assis), activité avant.
     Décision 3,5 s après le pic (le temps de voir l'immobilité).

Évaluation honnête : LAISSER UN SUJET DE CÔTÉ (P1 / P2 / P3, pièces vides réparties), exactement le même score que
posture_rapport.py (chute détectée si une alerte arrive ≥ 0,5 s avant le début de la chute ou après ; toute autre
alerte = fausse alerte ; fausses alertes par heure sur le temps sans chute). Le seuil de décision est choisi sur les
sujets d'entraînement seulement (validation imbriquée), jamais sur le sujet testé.

    python -m skeleton.chute2                       # évaluation + comparaison au modèle actuel (posture_rapport.json)
    python -m skeleton.chute2 --rappel-cible 0.8    # autre compromis rappel / fausses alertes
    python -m skeleton.chute2 train     # modèle final pour le direct -> checkpoints/chute2.joblib
    python -m skeleton.chute2 verif-direct <prise> ...     # rejoue une prise dans le détecteur en flux (LiveFall)

En direct (dashboard_direct, direct --chute2) : la référence de bruit vient des 20 s de calibration « salle vide »,
car le niveau des cartes saute de 8 à 16 dB entre séances (derive_radio.py).
"""
import argparse
import collections
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from . import config as cfg                                    # noqa: E402
from . import donnees as DN                                   # noqa: E402
from . import finetune as FT                                   # noqa: E402
from .localisation import load_take                            # noqa: E402
from .posture_rapport import collect                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "results", "chute2_rapport.json")
FS = 10.0                       # Hz, échelle de travail des énergies
SMOOTH_S = 0.5                  # lissage de l'énergie
MERGE_S = 3.0                   # deux pics plus proches = un seul événement
PRE = (-3.0, -1.5)              # fenêtre « avant » (s, relative au pic)
POST = (1.5, 3.5)               # fenêtre « après » : immobilité / nouvel état
DECIDE_S = POST[1]              # décision à pic + 3,5 s
TRIGGER = 1.6                   # déclencheur : 2e plus forte énergie relative ≥ 1,6 × bruit de la salle vide
REFRACT_S = 10.0                # une alerte par événement : pas de nouvelle alerte pendant 10 s


# --------------------------------------------------------------------------
# Signaux
# --------------------------------------------------------------------------
def energy_series(P):
    """{RX: (t_ms, clean, act)} -> t (s, grille 10 Hz depuis le début commun), énergie absolue (T, 4), niveau dB (T, 4)."""
    t0 = max(v[0][0] for v in P.values())
    t1 = min(v[0][-1] for v in P.values())
    grid = np.arange(t0, t1, 1000.0 / FS)
    E = np.full((len(grid), len(cfg.RX_NAMES)), np.nan)
    L = np.full_like(E, np.nan)
    HF = np.full_like(E, np.nan)                                       # part d'énergie rapide (3–10 Hz)
    k = int(SMOOTH_S * 50)
    from scipy.signal import butter, sosfiltfilt
    sos_hi = butter(4, [3.0, 10.0], btype="band", fs=50, output="sos")
    for j, n in enumerate(cfg.RX_NAMES):
        if n not in P:
            continue
        t, C, A = P[n]
        e = np.sqrt((A ** 2).mean(1))                                  # énergie instantanée, bande 0,3–10 Hz
        e = np.sqrt(np.convolve(e ** 2, np.ones(k) / k, mode="same"))  # RMS glissant 0,5 s
        lv = np.convolve(C.mean(1), np.ones(k) / k, mode="same")
        h = np.sqrt((sosfiltfilt(sos_hi, A, axis=0) ** 2).mean(1)) if len(A) > 60 else np.zeros(len(A))
        h = np.sqrt(np.convolve(h ** 2, np.ones(k) / k, mode="same"))
        E[:, j] = np.interp(grid, t, e)
        L[:, j] = 20 * np.log10(np.maximum(np.interp(grid, t, lv), 1e-6))
        HF[:, j] = np.interp(grid, t, h / np.maximum(e, 1e-6))
    return (grid - grid[0]) / 1000.0, grid[0], E, L, HF


SESSION_WIN_MS = 15 * 60 * 1000    # prises vides à moins de 15 min de la plus proche = même état radio


class SessionFloors(object):
    """Référence « salle vide » PAR SÉANCE : le niveau des cartes saute de 8 à 16 dB entre séances (derive_radio).
    Pour une prise (heure t0), on prend la prise 01_vide la plus proche dans le temps et toutes celles à moins de
    15 min d'elle ; la prise elle-même est exclue (une prise vide testée ne sert pas à sa propre référence)."""

    def __init__(self, camp):
        self.items = []
        for t in DN.takes(camp):
            if not DN.is_empty_reference(t):                 # ancienne 01_vide (pas les EMPTY_NN des prises)
                continue
            dd = t["dir"]
            meta = FT.read_meta(dd)
            P = load_take(dd)
            if meta is None or len(P) != len(cfg.RX_NAMES):
                continue
            _, _, E, L, _ = energy_series(P)
            self.items.append((meta["t0_ms"], os.path.normpath(dd), np.nanmedian(E[int(2 * FS):], 0),
                               np.nanmedian(L[int(2 * FS):], 0)))
        if not self.items:
            raise SystemExit("pas de prise « vide » dans %s : référence de bruit impossible" % camp)

    def get(self, t0_ms, exclude=None):
        it = [x for x in self.items if x[1] != (os.path.normpath(exclude) if exclude else None)]
        near = min(it, key=lambda x: abs(x[0] - t0_ms))
        grp = [x for x in it if abs(x[0] - near[0]) <= SESSION_WIN_MS]
        return np.median([x[2] for x in grp], 0), np.median([x[3] for x in grp], 0)

    def latest(self):
        return self.get(max(x[0] for x in self.items) + 1)


def rel_motion(E, floor):
    R = E / floor[None, :]
    S = np.sort(np.nan_to_num(R, nan=0.0), 1)[:, -2]                  # 2e plus forte : ≥ 2 récepteurs d'accord
    return R, S


def candidates(t, S):
    """Pics de S au-dessus du déclencheur, séparés d'au moins MERGE_S."""
    from scipy.signal import find_peaks
    idx, _ = find_peaks(S, height=TRIGGER, distance=int(MERGE_S * FS))
    lo, hi = -PRE[0], t[-1] - DECIDE_S
    return [i for i in idx if lo <= t[i] <= hi]


def event_features(t, R, S, L, HF, ref_lev, i):
    """Caractéristiques d'un événement au pic i (n'utilise que [pic − 3 s, pic + 3,5 s])."""
    def win(a, b):
        return (t >= t[i] + a) & (t < t[i] + b)
    pre, post, peak = win(*PRE), win(*POST), win(-1.0, 1.0)
    half = S >= S[i] / 2                                               # largeur du pic à mi-hauteur
    j0 = i
    while j0 > 0 and half[j0 - 1] and t[i] - t[j0 - 1] < 4:
        j0 -= 1
    j1 = i
    while j1 < len(S) - 1 and half[j1 + 1] and t[j1 + 1] - t[i] < 4:
        j1 += 1
    peaks_rx = np.sort(np.nanmax(R[peak], 0))[::-1]                    # intensité par RX, triée (indépendant du côté)
    dlev = np.nanmean(L[post], 0) - np.nanmean(L[pre], 0)              # changement durable du niveau (dB) par RX
    shadow_pre = np.abs(np.nanmean(L[pre], 0) - ref_lev)               # écart à la salle vide avant / après :
    shadow_post = np.abs(np.nanmean(L[post], 0) - ref_lev)             # au sol, le corps passe sous les liens
    hf_peak = np.nanmean(HF[peak], 0)
    f = [np.log(S[i]), np.log(np.nanmean(S[pre]) + 1e-3), np.log(np.nanmean(S[post]) + 1e-3),
         np.log(np.nanmean(S[post]) + 1e-3) - np.log(S[i]),            # retombée après le pic
         (j1 - j0) / FS,                                               # largeur du pic (s)
         np.log(S[i] + 1e-3) - np.log(np.nanmean(S[win(-1.5, -0.5)]) + 1e-3),   # brusquerie de la montée
         np.nanmean(hf_peak), np.nanmax(hf_peak)]                      # part d'énergie rapide au pic
    f += list(np.log(peaks_rx + 1e-3))
    f += list(dlev) + [np.nanmax(np.abs(dlev)), np.nansum(np.abs(dlev))]
    f += [np.nansum(shadow_post) - np.nansum(shadow_pre), np.nanmax(shadow_post - shadow_pre)]
    f += list(np.nanstd(L[post], 0) - np.nanstd(L[pre], 0))
    return np.nan_to_num(np.array(f, float))


# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------
def campaign_takes(camp):
    """Prises utilisables : sujet connu ou salle vide (le passage à l'aveugle, personne non renseignée, est exclu)."""
    return [d for d in collect(camp) if DN.info(d)["sujet"] != "inconnu"]


def load_events(camp):
    SF = SessionFloors(camp)
    takes = []
    for d in campaign_takes(camp):
        meta = FT.read_meta(d)
        floor, ref_lev = SF.get(meta["t0_ms"], exclude=d)
        P = load_take(d)
        if len(P) < 2:
            continue
        t, start_ms, E, L, HF = energy_series(P)
        off = (start_ms - meta["t0_ms"]) / 1000.0                     # t (énergie) -> temps des consignes
        R, S = rel_motion(E, floor)
        segs = meta["consignes"]
        fall = next((g for g in segs if g[2] == "chute"), None)
        ev = []
        for i in candidates(t, S):
            tp = t[i] + off
            pos = fall is not None and fall[0] - 0.5 <= tp <= fall[1] + 1.5
            ev.append({"t": tp, "x": event_features(t, R, S, L, HF, ref_lev, i), "y": int(pos)})   # t = pic
        inf = DN.info(d)
        takes.append({"nom": os.path.relpath(d, camp).replace("\\", "/"), "sujet": inf["sujet"], "activite": inf["activite"],
                      "bloc": inf["bloc"],
                      "fall": fall, "dur": segs[-1][1], "events": ev, "t0_ms": meta["t0_ms"]})
    return takes, SF


# --------------------------------------------------------------------------
# Modèle et évaluation
# --------------------------------------------------------------------------
def make_clf():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=0)


def xy(takes):
    X = [e["x"] for tk in takes for e in tk["events"]]
    y = [e["y"] for tk in takes for e in tk["events"]]
    return np.array(X), np.array(y)


def choose_threshold(train_takes, target):
    """Seuil choisi par validation croisée INTERNE (un sujet d'entraînement de côté à la fois) :
    le plus haut seuil qui garde un rappel d'événements ≥ target sur les prédictions hors échantillon."""
    subs = sorted({tk["sujet"] for tk in train_takes if tk["sujet"] != "vide"})
    probs, labels = [], []
    for s in subs:
        tr = [tk for tk in train_takes if tk["sujet"] != s]
        te = [tk for tk in train_takes if tk["sujet"] == s]
        Xtr, ytr = xy(tr)
        Xte, yte = xy(te)
        if len(set(ytr)) < 2 or not len(Xte):
            continue
        m = make_clf().fit(Xtr, ytr)
        probs += list(m.predict_proba(Xte)[:, 1])
        labels += list(yte)
    probs, labels = np.array(probs), np.array(labels)
    if not (labels == 1).any():
        return 0.5
    best = 0.05
    for th in np.arange(0.05, 0.96, 0.01):
        if (probs[labels == 1] >= th).mean() >= target:
            best = th
    return float(best)


def from_fall(r, a):
    """L'alerte a (heure d'alerte, heure du pic) vient-elle de la chute elle-même ? (pic dans [début − 0,5 ; fin + 1,5])"""
    return r["fall"] is not None and r["fall"][0] - 0.5 <= a[1] <= r["fall"][1] + 1.5


def score(results):
    """Score STRICT (audit du 07/12) : une chute n'est détectée que par une alerte issue de l'événement de la chute ;
    toute alerte issue d'un autre mouvement dont le pic tombe dans le temps sans chute est une fausse alerte.
    Le score « souple » de posture_rapport.stats (toute alerte après le début − 0,5 s) est donné à côté."""
    falls = detected = loose = fa = 0
    dur_nofall = 0.0
    for r in results:
        if r["fall"] is not None:
            falls += 1
            detected += any(from_fall(r, a) for a in r["alerts"])
            loose += any(a[0] >= r["fall"][0] - 0.5 for a in r["alerts"])
            fa += sum(1 for a in r["alerts"] if not from_fall(r, a) and a[1] < r["fall"][0] - 0.5)
            dur_nofall += r["fall"][0]
        else:
            fa += len(r["alerts"])
            dur_nofall += r["dur"]
    return {"chutes": falls, "chutes_detectees": int(detected), "rappel": detected / max(falls, 1),
            "chutes_detectees_score_souple": int(loose),
            "fausses_alertes": int(fa), "duree_sans_chute_s": round(dur_nofall, 1),
            "fausses_alertes_par_heure": fa / max(dur_nofall, 1) * 3600}


KINDS = {"vide": "salle vide", "localisation": "déplacements (localisation)", "allers-retours": "déplacements (localisation)",
         "s-asseoir": "s'asseoir", "se-lever": "se lever", "s-allonger": "s'allonger", "assis": "assis", "debout": "debout",
         "marche": "marche", "chute": "avant la chute"}


def kind_of(r):
    """Type d'activité d'une prise (pour les fausses alertes par type)."""
    return KINDS.get(r["activite"], r["activite"])


def by_kind(results):
    """Fausses alertes et prises « faux amis » qui déclenchent, par type d'activité."""
    out = collections.OrderedDict()
    for r in results:
        k = kind_of(r)
        o = out.setdefault(k, {"prises": 0, "prises_avec_alerte": 0, "fausses_alertes": 0, "duree_s": 0.0})
        if r["fall"] is not None:
            n = sum(1 for a in r["alerts"] if not from_fall(r, a) and a[1] < r["fall"][0] - 0.5)
            o["duree_s"] += r["fall"][0]
        else:
            n = len(r["alerts"])
            o["duree_s"] += r["dur"]
        o["prises"] += 1
        o["prises_avec_alerte"] += int(n > 0)
        o["fausses_alertes"] += n
    return out


def evaluate(takes, target, fixed_th=None):
    vides = [tk for tk in takes if tk["sujet"] == "vide"]
    results, ths, delays = [], {}, []
    for i, p in enumerate(["P1", "P2", "P3"]):
        test = [tk for tk in takes if tk["sujet"] == p] + vides[i::3]
        train = [tk for tk in takes if tk not in test]
        th = fixed_th if fixed_th is not None else choose_threshold(train, target)
        ths[p] = th
        Xtr, ytr = xy(train)
        m = make_clf().fit(Xtr, ytr)
        for tk in test:
            alerts = []
            for e in tk["events"]:
                ta = e["t"] + DECIDE_S                                 # l'alerte part à la décision
                if (not alerts or ta - alerts[-1][0] >= REFRACT_S) and m.predict_proba(e["x"][None])[0, 1] >= th:
                    alerts.append((ta, e["t"]))                        # (heure d'alerte, heure du pic)
            results.append({"nom": tk["nom"], "sujet": tk["sujet"], "activite": tk["activite"], "fall": tk["fall"],
                            "dur": tk["dur"], "alerts": alerts})
            if tk["fall"] is not None:
                hit = [a[0] for a in alerts if from_fall(results[-1], a)]
                if hit:
                    delays.append(min(hit) - tk["fall"][0])            # depuis le TOP VOCAL (réaction du sujet incluse)
    s = score(results)
    s["seuils_par_pli"] = ths
    s["delai_median_s"] = float(np.median(delays)) if delays else None
    s["par_sujet"] = {p: score([r for r in results if r["sujet"] == p]) for p in ("P1", "P2", "P3")}
    s["par_type"] = by_kind(results)
    return s, results


# --------------------------------------------------------------------------
# Modèle final (toutes les prises) et détection en direct
# --------------------------------------------------------------------------
CKPT = os.path.join(HERE, "checkpoints", "chute2.joblib")
LIVE_BUF_S = 12.0               # tampon par RX : 3 s avant le pic + 3,5 s après + marges du filtre


def train_final(takes, floor, ref_lev, target, campagne):
    """Modèle sur TOUTES les prises de la campagne ; seuil choisi par validation interne (un sujet de côté)."""
    import datetime
    import joblib
    th = choose_threshold(takes, target)
    X, y = xy(takes)
    m = make_clf().fit(X, y)
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    joblib.dump({"model": m, "seuil": th, "floor": floor, "ref_lev": ref_lev, "campagne": campagne,
                 "rappel_cible": target, "n_evenements": int(len(y)), "n_chutes": int(y.sum()),
                 "date": datetime.datetime.now().isoformat(timespec="seconds")}, CKPT)
    return th


class LiveFall(object):
    """Détection de chute deux étapes en flux. push(rx, t_ms, v) reçoit les trames ;
    step(calibrating) toutes les ~0,5 s -> dict (dernier événement jugé, alerte éventuelle).
    Référence de bruit : calibration « salle vide » du direct si fournie, sinon celle de l'entraînement."""

    def __init__(self, path=CKPT):
        import joblib
        B = joblib.load(path)
        self.model, self.th = B["model"], B["seuil"]
        self.train_floor, self.train_lev = np.asarray(B["floor"]), np.asarray(B["ref_lev"])
        self.info = {"campagne": B["campagne"], "seuil": round(float(self.th), 2), "date": B["date"]}
        self.buf = {n: collections.deque() for n in cfg.RX_NAMES}
        self.recalibrer(use_training=True)

    def recalibrer(self, use_training=False):
        self.floor = self.train_floor if use_training else None
        self.ref_lev = self.train_lev if use_training else None
        self.calib = []
        self.last_peak_ms = -1e18
        self.last_alert_ms = -1e18
        self.last = None

    def push(self, rx, t_ms, v):
        d = self.buf[rx]
        d.append((t_ms, v))
        while d and d[0][0] < t_ms - LIVE_BUF_S * 1000:
            d.popleft()

    def _series(self):
        from .localisation import prep_rx
        P = {}
        for n, q in self.buf.items():
            if len(q) < 100:
                continue
            r = prep_rx(np.array([a for a, _ in q], float), np.stack([b for _, b in q]).astype(float))
            if r is not None:
                P[n] = r
        if len(P) < 2:
            return None
        return energy_series(P)

    def step(self, calibrating=False):
        s = self._series()
        if s is None:
            return {"etat": "attente"}
        t, start_ms, E, L, HF = s
        if calibrating:
            self.calib.append((np.nanmedian(E[-int(2 * FS):], 0), np.nanmedian(L[-int(2 * FS):], 0)))
            return {"etat": "calibration"}
        if self.floor is None:                                          # fin de la calibration du direct
            if self.calib:
                self.floor = np.nanmedian([c[0] for c in self.calib], 0)
                self.ref_lev = np.nanmedian([c[1] for c in self.calib], 0)
                self.floor = np.where(np.isfinite(self.floor), self.floor, self.train_floor)
                self.ref_lev = np.where(np.isfinite(self.ref_lev), self.ref_lev, self.train_lev)
            else:
                self.floor, self.ref_lev = self.train_floor, self.train_lev
        R, S = rel_motion(E, self.floor)
        alert = None
        for i in candidates(t, S):
            t_ms = start_ms + t[i] * 1000
            if t_ms <= self.last_peak_ms + MERGE_S * 1000:
                continue
            self.last_peak_ms = t_ms
            p = float(self.model.predict_proba(event_features(t, R, S, L, HF, self.ref_lev, i)[None])[0, 1])
            self.last = {"t_ms": t_ms, "proba": round(p, 3), "chute": p >= self.th}
            if p >= self.th and t_ms - self.last_alert_ms >= REFRACT_S * 1000:
                self.last_alert_ms = t_ms
                alert = dict(self.last)
        return {"etat": "ok", "mouvement": round(float(S[-1]), 2), "dernier": self.last, "alerte": alert}


def simulate_live(take_dir, path=CKPT, hop_s=0.5):
    """Rejoue une prise enregistrée trame par trame dans LiveFall (vérifie que le direct = l'hors-ligne)."""
    lf = LiveFall(path)
    frames = []
    for n in cfg.RX_NAMES:
        p = os.path.join(take_dir, n + ".csv")
        if os.path.exists(p) and os.path.getsize(p):
            a = np.loadtxt(p, delimiter=",", ndmin=2)
            frames += [(r[0], n, r[1:129]) for r in a]
    frames.sort(key=lambda f: f[0])
    alerts, events, nxt = [], [], frames[0][0] + hop_s * 1000
    for t_ms, n, v in frames:
        lf.push(n, t_ms, v)
        if t_ms >= nxt:
            nxt += hop_s * 1000
            r = lf.step()
            if r.get("dernier") and (not events or events[-1]["t_ms"] != r["dernier"]["t_ms"]):
                events.append(r["dernier"])
            if r.get("alerte"):
                alerts.append((r["alerte"]["t_ms"] - frames[0][0]) / 1000.0)
    return alerts, events, frames[0][0]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("commande", nargs="?", default="eval", choices=["eval", "train", "verif-direct"],
                    help="eval (défaut) : évaluation honnête ; train : modèle final pour le direct ; "
                         "verif-direct : rejoue des prises dans le détecteur en flux")
    ap.add_argument("--data", default=os.path.join(HERE, "..", "acquisition", "data"))
    ap.add_argument("--campagne", default="CLASSE_2026-12-07_S_milieu")
    ap.add_argument("--rappel-cible", type=float, default=0.9,
                    help="rappel visé sur les sujets d'entraînement pour choisir le seuil (défaut 0,9 = exigence EF-02)")
    ap.add_argument("prises", nargs="*", help="verif-direct : dossiers de prises à rejouer")
    a = ap.parse_args()

    camp = DN.resolve(a.campagne, a.data)
    if a.commande == "verif-direct":
        for d in a.prises:
            al, ev, _ = simulate_live(d)
            print("%s : %d événements jugés, alertes à %s s" % (d, len(ev), ", ".join("%.1f" % x for x in al) or "aucune"))
        return
    t0 = time.time()
    takes, SF = load_events(camp)
    if a.commande == "train":
        floor, ref_lev = SF.latest()                                   # secours si le direct n'est pas calibré
        th = train_final(takes, floor, ref_lev, a.rappel_cible, a.campagne)
        print("modèle final : %d prises, seuil %.2f (rappel visé %.0f %%) -> %s" % (len(takes), th, 100 * a.rappel_cible, CKPT))
        return
    n_ev = sum(len(tk["events"]) for tk in takes)
    n_pos = sum(e["y"] for tk in takes for e in tk["events"])
    falls = [tk for tk in takes if tk["fall"] is not None]
    caught = sum(any(e["y"] for e in tk["events"]) for tk in falls)
    print("%d prises (%s) chargées en %.0f s · référence salle vide par séance (prise vide la plus proche ± 15 min)"
          % (len(takes), dict(collections.Counter(tk["sujet"] for tk in takes)), time.time() - t0))
    print("étape 1 (déclencheur) : %d événements, dont %d liés à une chute ; %d/%d chutes déclenchent au moins un événement"
          % (n_ev, n_pos, caught, len(falls)))

    s, results = evaluate(takes, a.rappel_cible)
    ref = None
    pr = os.path.join(HERE, "results", "posture_rapport.json")
    if os.path.exists(pr):
        with open(pr, encoding="utf-8") as f:
            ref = json.load(f).get("apres")
    lo, hi = wilson(s["chutes_detectees"], s["chutes"])
    print("\nLAISSER UN SUJET DE CÔTÉ — seuil choisi sur les sujets d'entraînement (rappel visé %.0f %%)" % (100 * a.rappel_cible))
    print("  chutes détectées (alerte issue de la chute elle-même) : %d/%d (%.0f %%, IC 95 %% %.0f–%.0f %%)"
          % (s["chutes_detectees"], s["chutes"], 100 * s["rappel"], 100 * lo, 100 * hi))
    print("  score souple de posture_rapport (toute alerte après le top − 0,5 s) : %d/%d%s"
          % (s["chutes_detectees_score_souple"], s["chutes"],
             " · TCN avec ce même score souple : %d/%d" % (ref["chutes_detectees"], ref["chutes"]) if ref else ""))
    print("  fausses alertes : %d en %.0f min d'activités scénarisées (%.0f /h%s)"
          % (s["fausses_alertes"], s["duree_sans_chute_s"] / 60, s["fausses_alertes_par_heure"],
             " ; TCN %.0f /h" % ref["fausses_alertes_par_heure"] if ref else ""))
    print("  délai médian de l'alerte depuis le TOP VOCAL (réaction du sujet + 3,5 s d'attente incluses) : %s s"
          % ("%.1f" % s["delai_median_s"] if s["delai_median_s"] is not None else "-"))
    print("  seuils choisis par pli : %s" % ", ".join("%s %.2f" % kv for kv in s["seuils_par_pli"].items()))
    for p, sp in s["par_sujet"].items():
        print("    sujet %s : chutes %d/%d · fausses alertes %d en %.0f s" % (p, sp["chutes_detectees"], sp["chutes"],
                                                                      sp["fausses_alertes"], sp["duree_sans_chute_s"]))
    print("  par type d'activité (prises qui déclenchent au moins une fausse alerte) :")
    for k, o in s["par_type"].items():
        print("    %-30s %2d/%-2d prises · %3d fausses alertes en %5.0f s" % (k, o["prises_avec_alerte"], o["prises"],
                                                                         o["fausses_alertes"], o["duree_s"]))
    sess = collections.defaultdict(lambda: [0, 0])                    # chutes par séance (heure de la prise)
    by_name = {tk["nom"]: tk for tk in takes}
    for r in results:
        if r["fall"] is not None:
            h = time.localtime(by_name[r["nom"]]["t0_ms"] / 1000).tm_hour
            k = "matin" if h < 13 else "après-midi"
            sess[k][0] += any(from_fall(r, x) for x in r["alerts"])
            sess[k][1] += 1
    s["chutes_par_seance"] = {k: {"detectees": v[0], "chutes": v[1]} for k, v in sess.items()}
    print("  chutes par séance : %s (les activités de contrôle sont toutes du matin)"
          % ", ".join("%s %d/%d" % (k, v[0], v[1]) for k, v in sess.items()))
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"campagne": a.campagne, "methode": "deux étapes : déclencheur (≥ 2 RX) + classement de l'événement (forêt aléatoire)",
                   "evaluation": "laisser un sujet de côté, seuil par validation interne, score strict (alerte issue de la chute), "
                                 "référence salle vide par séance, passage à l'aveugle exclu", "rappel_cible": a.rappel_cible,
                   "resultat": s, "ic95_rappel": [lo, hi], "reference_modele_actuel": ref,
                   "alertes_par_prise": results}, f, indent=1, ensure_ascii=False, default=float)
    print("->", OUT_JSON)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(c - h), float(c + h)


if __name__ == "__main__":
    main()
