# -*- coding: utf-8 -*-
"""
LOCALISATION : sur quel repère de la grille A1..D4 se tient la personne (immobile) ?

Principe physique (mesuré le 07/12, émetteur S au milieu de la zone) : une personne debout entre S et un
récepteur fait de l'OMBRE sur ce lien -> le niveau reçu par ce RX baisse de 2 à 6 dB, de façon répétable.
La forme fine du spectre, elle, ne se reproduit pas d'un retour à l'autre. Le modèle s'appuie donc sur :
  - le NIVEAU reçu par chaque RX (dB), RELATIF à une référence « salle vide » prise juste avant ;
  - l'AGITATION de chaque lien (respiration, oscillations, bande 0,3–10 Hz), relative à la même référence ;
  - (option « complet ») la forme grossière du spectre sur 8 sous-bandes.
Signal : pré-traitement officiel du projet (csi_preprocess.py) : rejet des trames/sous-porteuses invalides,
47 sous-porteuses fiables, filtre de Hampel, ré-échantillonnage 50 Hz, Butterworth « activité ».

Données : acquisition/data/CLASSE_<...>/02_localisation/<sujet>/<prise>/{RX1..RX4.csv, labels.csv}
  labels.csv : « vide » (référence, début de prise), « debout » + repère dans « detail », « marche ».
  Sans segment « vide » dans la prise, la référence est la médiane des prises 01_vide/ de la campagne.

    python -m skeleton.localisation eval                  # campagne la plus récente
    python -m skeleton.localisation eval --campagne CLASSE_2026-12-07_S_milieu
    python -m skeleton.localisation eval --features complet
    python -m skeleton.localisation train                 # -> checkpoints/localisation.joblib
    python -m skeleton.direct --localisation              # direct (calibration « salle vide » au démarrage)

Évaluations (jamais de fenêtre de test voisine d'une fenêtre d'entraînement) :
  - « intra-prise » : chaque arrêt prédit d'après les AUTRES arrêts de la même prise. Valable seulement pour les
    prises où chaque repère revient plusieurs fois en alternance (ex. A1-D4 aller-retour) : l'alternance
    empêche une dérive lente de passer pour de la position ;
  - « laisser une prise de côté » : chaque prise prédite par un modèle entraîné sur les autres (≥ 2 prises).
"""
import argparse
import csv
import glob
import json
import logging
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import csi_preprocess as CP                                    # noqa: E402  (pré-traitement du projet)

from . import config as cfg                                    # noqa: E402

DATA = os.path.join(ROOT, "acquisition", "data")
CKPT = os.path.join(HERE, "checkpoints", "localisation.joblib")
RESULTS = os.path.join(HERE, "results", "localisation_eval.json")

GRID = [c + str(i) for c in "ABCD" for i in range(1, 5)]
QUAD_NAMES = ["bas-gauche (RX1)", "haut-gauche (RX4)", "bas-droite (RX2)", "haut-droite (RX3)"]
WIN_S, HOP_S, SKIP_S, END_S = 2.0, 0.5, 5.0, 1.0      # 5 s : la personne finit de se stabiliser (mesuré le 07/12)
REF_SKIP_S = 2.0                                       # début du segment « vide » ignoré
MIN_SAMPLES = 40                                       # échantillons à 50 Hz dans une fenêtre (0,8 s)
N_SUB = 8                                              # sous-bandes pour la forme grossière
PER_RX = 2 + N_SUB                                     # niveau, agitation, forme(8)

logging.getLogger("csi").setLevel(logging.ERROR)
PREP = CP.Config()                                     # fs 50 Hz, Hampel actif, réglages du projet
_KEEP = CP.parse_index_spec(PREP.keep_sc)
_KEEP = _KEEP[np.argsort(CP.sc_freq_index(_KEEP))]
SOS_ACT = CP.design_filter(PREP.fs, CP.PRESETS["activity"]["low"], CP.PRESETS["activity"]["high"], PREP.order)


def quadrant(rep):
    return ("AB".find(rep[0]) < 0) * 2 + (int(rep[1]) > 2)


def grid_xy(rep):
    """Position en « cases » (écart entre deux croix) : A1 = (0, 0), D4 = (3, 3)."""
    return np.array(["ABCD".index(rep[0]), int(rep[1]) - 1], float)


def load_reperes(campagne_dir):
    """reperes.csv -> {repère: (x, y) en m}, ou None s'il n'est pas (entièrement) rempli."""
    p = os.path.join(campagne_dir, "reperes.csv")
    if not os.path.exists(p):
        return None
    out = {}
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                out[r["repere"]] = (float(r["x_m"]), float(r["y_m"]))
            except (ValueError, TypeError, KeyError):
                return None
    return out if len(out) == 16 else None


# --------------------------------------------------------------------------
# Pré-traitement (csi_preprocess) et caractéristiques
# --------------------------------------------------------------------------
def prep_rx(ts, raw):
    """ts (n,) ms, raw (n, 128) valeurs (imag, réel) -> (t_ms (m,), amplitude nettoyée (m, 47),
    amplitude filtrée bande activité (m, 47)) sur une grille 50 Hz ; None si trop court."""
    ts = np.asarray(ts, float)
    raw = np.asarray(raw, float)
    o = np.argsort(ts, kind="stable")
    ts, raw = ts[o], raw[o]
    ts, u = np.unique(ts, return_index=True)
    raw = raw[u]
    if len(ts) < MIN_SAMPLES:
        return None
    bad = CP.header_outlier_rows(raw) if PREP.header_check else np.zeros(len(raw), bool)
    csi, _ = CP.build_csi(raw, _KEEP, bad, PREP.max_bad_sc_frac)
    amp = np.abs(csi)
    inv = np.isnan(amp)
    if (~inv.all(1)).sum() < MIN_SAMPLES:
        return None
    try:
        tn, clean, filt, _, _ = CP._feature_pipeline(ts, amp, inv, PREP, SOS_ACT, PREP.hampel_rel_floor)
    except ValueError:                                  # signal trop court pour le filtre
        return None
    return ts[0] + tn * 1000.0, clean, filt


def load_take(d):
    """{RXn: prep_rx(...)} pour un dossier de prise (RXn.csv : timestamp_ms + 128 valeurs)."""
    out = {}
    for n in cfg.RX_NAMES:
        p = os.path.join(d, n + ".csv")
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            continue
        a = np.loadtxt(p, delimiter=",", ndmin=2)
        if a.shape[1] < 129:
            continue
        r = prep_rx(a[:, 0], a[:, 1:129])
        if r is not None:
            out[n] = r
    return out


def window_features(P, t0_ms, t1_ms):
    """Caractéristiques ABSOLUES d'une fenêtre : par RX [niveau dB, log agitation, forme(8)] ; NaN si RX absent."""
    parts = []
    for n in cfg.RX_NAMES:
        if n not in P:
            parts.append(np.full(PER_RX, np.nan))
            continue
        t, C, F = P[n]
        i0, i1 = np.searchsorted(t, [t0_ms, t1_ms])
        if i1 - i0 < MIN_SAMPLES:
            parts.append(np.full(PER_RX, np.nan))
            continue
        c, f = C[i0:i1], F[i0:i1]
        m = max(float(c.mean()), 1e-6)
        lvl = 20 * np.log10(m)
        agit = np.log(np.sqrt((f ** 2).mean()) / m + 1e-9)
        shape = np.log(np.array([b.mean() for b in np.array_split(c.mean(0), N_SUB)]) / m + 1e-9)
        parts.append(np.concatenate([[lvl, agit], shape]))
    return np.concatenate(parts)


def segment_features(P, a_ms, b_ms):
    """Fenêtres de WIN_S (pas HOP_S) dans [a, b) -> (k, d)."""
    X = []
    t = a_ms
    while t + WIN_S * 1000 <= b_ms:
        X.append(window_features(P, t, t + WIN_S * 1000))
        t += HOP_S * 1000
    return np.array(X)


FEATURE_SETS = {
    "niveau": lambda d: d % PER_RX == 0,
    "niveau+agitation": lambda d: d % PER_RX < 2,
    "complet": lambda d: np.ones_like(d, bool),
}
DEFAULT_FEATURES = "niveau"                    # le plus robuste avec peu de données (mesuré le 07/12)


def select(X, fs):
    return X[:, FEATURE_SETS[fs](np.arange(X.shape[1]))]


# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------
def find_passes(root=DATA, seance=None):
    """Passages de localisation (16 repères ou allers-retours A1↔D4) de toutes les séances, ou d'une seule.
    Ancienne organisation (CLASSE_*/02_localisation/<sujet>/<prise>) ou nouvelle (<date>/<variante>/localisation_NNN)."""
    from . import donnees as DN
    out = []
    for camp in ([seance] if seance else DN.seances(root)):
        for t in DN.takes(camp):
            if t["activite"] not in ("localisation", "allers-retours"):
                continue
            name = DN.name(camp, root)
            out.append({"dir": t["dir"], "sujet": t["sujet"], "prise": t["nom"], "campagne_dir": camp,
                        "campagne": name, "id": "%s/%s/%s" % (name, t["sujet"], t["nom"])})
    return out


def read_labels(d):
    with open(os.path.join(d, "labels.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


_CAMP_REF = {}


def campaign_reference(camp_dir):
    """Médiane des caractéristiques des prises 01_vide/ de la campagne (None s'il n'y en a pas)."""
    if camp_dir in _CAMP_REF:
        return _CAMP_REF[camp_dir]
    from . import donnees as DN
    refs = []
    for v in [t["dir"] for t in DN.takes(camp_dir) if DN.is_empty_reference(t)]:
        P = load_take(v)
        rows = read_labels(v)
        a, b = int(rows[0]["debut_ms"]), int(rows[-1]["fin_ms"])
        W = segment_features(P, a + REF_SKIP_S * 1000, b - 1000)
        if len(W):
            refs.append(np.nanmedian(W, 0))
    _CAMP_REF[camp_dir] = np.nanmedian(refs, 0) if refs else None
    return _CAMP_REF[camp_dir]


def take_reference(P, rows, camp_dir, mode):
    """Référence « salle vide » d'une prise : segment « vide » de la prise (mode 'prise', repli sur la campagne),
    prises 01_vide (mode 'campagne'), ou aucune."""
    if mode == "aucune":
        return None, "aucune"
    if mode == "prise":
        segs = [r for r in rows if r["etiquette"] == "vide"
                and int(r["fin_ms"]) - int(r["debut_ms"]) >= 10000]
        if segs:
            W = np.concatenate([segment_features(P, int(r["debut_ms"]) + REF_SKIP_S * 1000, int(r["fin_ms"]) - 1000)
                                for r in segs])
            if len(W):
                return np.nanmedian(W, 0), "vide de la prise"
    ref = campaign_reference(camp_dir)
    return ref, ("vides de la campagne" if ref is not None else "aucune (pas de prise vide)")


def pass_samples(p, ref_mode="prise"):
    """-> X relatifs (n, d), repères (n,), numéro d'arrêt (n,), référence utilisée."""
    rows = read_labels(p["dir"])
    P = load_take(p["dir"])
    ref, ref_src = take_reference(P, rows, p["campagne_dir"], ref_mode)
    X, y, stop = [], [], []
    k = 0
    for r in rows:
        if r["etiquette"] != "debout" or r["detail"] not in GRID:
            continue
        W = segment_features(P, int(r["debut_ms"]) + SKIP_S * 1000, int(r["fin_ms"]) - END_S * 1000)
        if len(W):
            X.append(W - ref if ref is not None else W)
            y += [r["detail"]] * len(W)
            stop += [k] * len(W)
        k += 1
    X = np.concatenate(X) if X else np.zeros((0, PER_RX * 4))
    return X, np.array(y), np.array(stop), (ref, ref_src)


def load_all(passes, ref_mode="prise"):
    X, y, stop, grp, refs = [], [], [], [], []
    for i, p in enumerate(passes):
        Xi, yi, si, (ref, src) = pass_samples(p, ref_mode)
        print("  %-55s %3d fenêtres, %2d arrêts, %d repères · référence : %s"
              % (p["id"], len(Xi), len(set(si.tolist())), len(set(yi.tolist())), src))
        X.append(Xi), y.append(yi), stop.append(si), grp.append(np.full(len(Xi), i))
        if ref is not None:
            refs.append(ref)
    return (np.concatenate(X), np.concatenate(y), np.concatenate(stop), np.concatenate(grp),
            (np.nanmedian(refs, 0) if refs else None))


# --------------------------------------------------------------------------
# Modèles
# --------------------------------------------------------------------------
def make_model(name, seed=0):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    if name == "knn":
        return make_pipeline(imp, StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance"))
    if name == "logreg":
        return make_pipeline(imp, StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))
    if name == "foret":
        return make_pipeline(imp, RandomForestClassifier(300, min_samples_leaf=3, n_jobs=-1, random_state=seed))
    if name == "foret_xy":
        return make_pipeline(imp, RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=seed))
    raise ValueError(name)


MODELS = ["knn", "logreg", "foret", "foret_xy"]


def predict_xy(model, name, X):
    """-> positions prédites (n, 2) en cases, et probabilités par repère (n, 16) (None pour la régression)."""
    if name.endswith("_xy"):
        return model.predict(X), None
    P = np.zeros((len(X), 16))
    cols = [GRID.index(c) for c in model.classes_]
    P[:, cols] = model.predict_proba(X)
    xy = np.array([grid_xy(g) for g in GRID])
    return xy[P.argmax(1)], P


def nearest_rep(xy, allowed=None):
    reps = allowed or GRID
    G = np.array([grid_xy(g) for g in reps])
    return np.array([reps[i] for i in ((xy[:, None, :] - G[None]) ** 2).sum(-1).argmin(1)])


def metrics(true_reps, pred_xy, allowed=None):
    T = np.array([grid_xy(r) for r in true_reps])
    pr = nearest_rep(pred_xy, allowed)
    err = np.linalg.norm(pred_xy - T, axis=1)
    return {"n": int(len(T)),
            "exact": float(np.mean(pr == np.asarray(true_reps))),
            "quadrant": float(np.mean([quadrant(a) == quadrant(b) for a, b in zip(true_reps, pr)])),
            "erreur_moy_cases": float(err.mean()), "erreur_med_cases": float(np.median(err))}


def baselines(true_reps):
    reps = sorted(set(true_reps.tolist()))
    T = np.array([grid_xy(r) for r in true_reps])
    c = np.array([grid_xy(r) for r in reps]).mean(0)
    quads = {quadrant(r) for r in reps}
    return {"repères": reps, "hasard_exact": 1 / len(reps), "hasard_quadrant": 1 / len(quads),
            "centre_erreur_moy_cases": float(np.linalg.norm(T - c, axis=1).mean())}


def _stop_predictions(m, name, Xte, yte, sid):
    pxy, P = predict_xy(m, name, Xte)
    st_true, st_xy = [], []
    for s in np.unique(sid):
        k = sid == s
        st_true.append(yte[k][0])
        st_xy.append(grid_xy(GRID[int(P[k].mean(0).argmax())]) if P is not None else pxy[k].mean(0))
    return pxy, np.array(st_true), np.array(st_xy)


def evaluate(X, y, stop, grp, passes, names, fs, split="passage"):
    """Laisser une prise (ou un sujet) de côté."""
    keys = grp if split == "passage" else np.array([passes[g]["sujet"] for g in grp])
    folds = sorted(set(keys.tolist()))
    Xf = select(X, fs)
    allowed = sorted(set(y.tolist()))
    res = {}
    for name in names:
        rows_w, rows_s, per = [], [], {}
        for f in folds:
            te = keys == f
            if (~te).sum() == 0 or len(set(y[~te].tolist())) < 2:
                continue
            m = make_model(name)
            m.fit(Xf[~te], np.array([grid_xy(r) for r in y[~te]]) if name.endswith("_xy") else y[~te])
            pxy, st_t, st_xy = _stop_predictions(m, name, Xf[te], y[te], grp[te] * 1000 + stop[te])
            rows_w.append((y[te], pxy))
            rows_s.append((st_t, st_xy))
            per[passes[int(f)]["id"] if split == "passage" else "sujet " + str(f)] = metrics(st_t, st_xy, allowed)
        if rows_s:
            res[name] = {"par_arret": metrics(np.concatenate([a for a, _ in rows_s]), np.concatenate([b for _, b in rows_s]), allowed),
                         "par_fenetre_2s": metrics(np.concatenate([a for a, _ in rows_w]), np.concatenate([b for _, b in rows_w]), allowed),
                         "par_groupe": per}
    return res


def evaluate_intra(X, y, stop, grp, passes, names, fs):
    """Chaque arrêt prédit d'après les autres arrêts de la MÊME prise (prises où chaque repère revient ≥ 2 fois)."""
    Xf = select(X, fs)
    res = {}
    for name in names:
        all_t, all_p, per = [], [], {}
        for g in sorted(set(grp.tolist())):
            G = grp == g
            reps, counts = np.unique([y[G][stop[G] == s][0] for s in np.unique(stop[G])], return_counts=True)
            if len(reps) < 2 or counts.min() < 2:
                continue
            st_t, st_p = [], []
            for s in np.unique(stop[G]):
                te = G & (stop == s)
                tr = G & (stop != s)
                m = make_model(name)
                m.fit(Xf[tr], np.array([grid_xy(r) for r in y[tr]]) if name.endswith("_xy") else y[tr])
                _, t_, p_ = _stop_predictions(m, name, Xf[te], y[te], stop[te])
                st_t.append(t_[0])
                st_p.append(p_[0])
            per[passes[g]["id"]] = metrics(np.array(st_t), np.array(st_p), list(reps))
            all_t += st_t
            all_p += st_p
        if all_t:
            res[name] = {"par_arret": metrics(np.array(all_t), np.array(all_p), sorted(set(all_t))), "par_prise": per}
    return res


def print_results(title, res, base, keys=("par_arret", "par_fenetre_2s")):
    print("\n" + title)
    if not res:
        print("  (pas assez de données pour ce test)")
        return
    hdr = {"par_arret": "par arrêt (moyenne)", "par_fenetre_2s": "par fenêtre (2 s)"}
    print("  %-10s" % "modèle" + "".join(" | %-30s" % hdr[k] for k in keys))
    print("  %-10s" % "" + "".join(" | %7s %8s %13s" % ("exact", "quadrant", "erreur moy.") for _ in keys))
    for name, r in res.items():
        print("  %-10s" % name + "".join(" | %6.0f%% %7.0f%% %8.2f cases" % (
            100 * r[k]["exact"], 100 * r[k]["quadrant"], r[k]["erreur_moy_cases"]) for k in keys))
    print("  %-10s | %6.0f%% %7.0f%% %8.2f cases   (hasard ; « toujours au milieu des repères » pour l'erreur)" % (
        "référence", 100 * base["hasard_exact"], 100 * base["hasard_quadrant"], base["centre_erreur_moy_cases"]))
    best = max(res, key=lambda k: res[k]["par_arret"]["exact"])
    sub = res[best].get("par_groupe") or res[best].get("par_prise") or {}
    if sub:
        print("  détail (%s, par arrêt) :" % best)
        for g, m in sub.items():
            print("    %-55s exact %3.0f%% (%d arrêts)  quadrant %3.0f%%  erreur %.2f cases" % (
                g, 100 * m["exact"], m["n"], 100 * m["quadrant"], m["erreur_moy_cases"]))


# --------------------------------------------------------------------------
# Direct
# --------------------------------------------------------------------------
class LiveLocaliser(object):
    """Position à partir des tampons du LiveClassifier : pré-traitement sur les 6 dernières secondes,
    caractéristiques sur les 2 dernières, relatives à la référence « salle vide »."""

    def __init__(self, path=CKPT):
        import joblib
        b = joblib.load(path)
        self.model, self.name, self.fs = b["model"], b["name"], b["features"]
        self.ref = b.get("reference")
        self.campagne = b.get("campagne")
        self._calib = []

    def _features(self, buffers, now_ms):
        P = {}
        for n, q in buffers.items():
            if len(q) < MIN_SAMPLES:
                continue
            ts = np.array([a for a, _ in q], float)
            raw = np.stack([b for _, b in q]).astype(float)
            r = prep_rx(ts, raw)
            if r is not None:
                P[n] = r
        if not P:
            return None
        return window_features(P, now_ms - WIN_S * 1000, now_ms + 1)

    def add_calibration(self, buffers, now_ms):
        """Pendant la calibration (zone vide) : accumule une fenêtre de référence."""
        x = self._features(buffers, now_ms)
        if x is not None:
            self._calib.append(x)

    def finish_calibration(self):
        if self._calib:
            self.ref = np.nanmedian(self._calib, 0)
        n = len(self._calib)
        self._calib = []
        return n

    def step(self, buffers, now_ms):
        x = self._features(buffers, now_ms)
        if x is None:
            return None
        if self.ref is not None:
            x = x - self.ref
        xy, P = predict_xy(self.model, self.name, select(x[None], self.fs))
        allowed = [GRID[i] for i in range(16) if P is not None and P[0, i] > 0] or None
        rep = nearest_rep(xy, allowed)[0] if P is None else GRID[int(P[0].argmax())]
        conf = float(P[0].max()) if P is not None else None
        return {"repere": rep, "quadrant": QUAD_NAMES[quadrant(rep)], "confiance": conf, "xy_cases": xy[0].tolist()}


# --------------------------------------------------------------------------
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["eval", "train"])
    ap.add_argument("--features", choices=["auto"] + sorted(FEATURE_SETS), default="auto",
                    help="auto (défaut) : eval essaie les 3 jeux et retient le meilleur ; train reprend ce choix")
    ap.add_argument("--reference", choices=["prise", "campagne", "aucune"], default="prise",
                    help="référence « salle vide » : segment vide de chaque prise (défaut), prises 01_vide, ou aucune")
    ap.add_argument("--modele", choices=MODELS, default=None, help="train : modèle à garder (défaut : le meilleur à l'éval)")
    ap.add_argument("--par-sujet", action="store_true", help="eval : aussi laisser un sujet de côté")
    ap.add_argument("--exclure", nargs="*", default=[], help="prises à écarter (morceau du chemin, ex. ordre1_002)")
    ap.add_argument("--campagne", default=None,
                    help="dossier CLASSE_<...> à utiliser (défaut : le plus récent). Une empreinte est propre à une "
                         "salle et à un montage : ne jamais mélanger deux campagnes dans un même modèle")
    a = ap.parse_args()

    from . import donnees as DN
    seance = DN.resolve(a.campagne) if a.campagne else DN.latest(activites=("localisation",))
    camp_name = DN.name(seance)
    print("Séance utilisée : %s%s" % (camp_name, "" if a.campagne else " (la plus récente ; --campagne pour en choisir une)"))
    passes = [p for p in find_passes(seance=seance) if not any(e in p["id"] for e in a.exclure)]
    if not passes:
        raise SystemExit("aucune prise retenue dans %s" % camp_name)
    print("Prises (%d) :" % len(passes))
    X, y, stop, grp, ref = load_all(passes, a.reference)
    if load_reperes(passes[0]["campagne_dir"]) is None:
        print("  (reperes.csv non rempli : erreurs données en cases, écart entre deux croix)")

    if a.action == "eval":
        base = baselines(y)
        sets = sorted(FEATURE_SETS) if a.features == "auto" else [a.features]
        out = {"campagne": camp_name, "prises": [p["id"] for p in passes], "reference": a.reference,
               "fenetre_s": WIN_S, "debut_arret_ignore_s": SKIP_S, "references": base, "par_features": {}}
        best = None                                      # (clé de tri, features, modèle, test)
        for fs in sets:
            r = {"intra_prise": evaluate_intra(X, y, stop, grp, passes, MODELS, fs)}
            print_results("[%s] INTRA-PRISE : chaque arrêt prédit d'après les autres arrêts de la même prise" % fs,
                          r["intra_prise"], base, keys=("par_arret",))
            if len(passes) >= 2:
                r["laisser_une_prise"] = evaluate(X, y, stop, grp, passes, MODELS, fs)
                print_results("[%s] LAISSER UNE PRISE DE CÔTÉ : chaque prise prédite par un modèle entraîné sur les autres"
                              % fs, r["laisser_une_prise"], base)
            if a.par_sujet and len({p["sujet"] for p in passes}) >= 2:
                r["laisser_un_sujet"] = evaluate(X, y, stop, grp, passes, MODELS, fs, split="sujet")
                print_results("[%s] LAISSER UN SUJET DE CÔTÉ" % fs, r["laisser_un_sujet"], base)
            out["par_features"][fs] = r
            test = "laisser_une_prise" if r.get("laisser_une_prise") else "intra_prise"
            for mname, res in r[test].items():
                k = (test == "laisser_une_prise", res["par_arret"]["exact"], res["par_arret"]["quadrant"],
                     -res["par_arret"]["erreur_moy_cases"], fs == DEFAULT_FEATURES)
                if best is None or k > best[0]:
                    best = (k, fs, mname, test)
        if best:
            out["meilleur"] = {"features": best[1], "modele": best[2], "test": best[3]}
            print("\n=> MEILLEUR : features « %s », modèle « %s » (critère : repère exact, test %s)"
                  % (best[1], best[2], best[3].replace("_", " ")))
        if len(passes) < 2:
            print("   ATTENTION : 1 seule prise -> seul le test intra-prise est possible. Enregistrer une 2e prise "
                  "(même montage) pour le test qui compte : « laisser une prise de côté ».")
        os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
        with open(RESULTS, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        print("->", RESULTS)
        return

    # train : features et modèle repris de la dernière évaluation de CETTE campagne (sinon : niveau + logreg)
    import joblib
    fs, name = (None if a.features == "auto" else a.features), a.modele
    if (fs is None or name is None) and os.path.exists(RESULTS):
        with open(RESULTS, encoding="utf-8") as f:
            r = json.load(f)
        if r.get("campagne") == camp_name and r.get("meilleur"):
            fs = fs or r["meilleur"]["features"]
            name = name or r["meilleur"]["modele"]
    fs, name = fs or DEFAULT_FEATURES, name or "logreg"
    m = make_model(name)
    m.fit(select(X, fs), np.array([grid_xy(r) for r in y]) if name.endswith("_xy") else y)
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    joblib.dump({"model": m, "name": name, "features": fs, "reference": ref, "campagne": camp_name,
                 "passages": [p["id"] for p in passes], "fenetre_s": WIN_S, "reperes": sorted(set(y.tolist()))}, CKPT)
    print("modèle %s (features %s) entraîné sur %d prise(s) de %s, repères %s -> %s"
          % (name, fs, len(passes), camp_name, ", ".join(sorted(set(y.tolist()))), CKPT))


if __name__ == "__main__":
    main()
