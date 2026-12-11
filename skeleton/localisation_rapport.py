# -*- coding: utf-8 -*-
"""
RAPPORT DE LOCALISATION : statistiques complètes (ROC AUC, matrices de confusion, précision/rappel par repère
et par zone) + prédiction du passage « mystère » (positions à l'aveugle, sans vérité terrain).

Réutilise le pré-traitement et les caractéristiques de skeleton/localisation.py (niveau reçu par RX,
agitation, forme du spectre), avec deux ajouts :
  - référence « salle vide » = les prises 01_vide enregistrées JUSTE AVANT (même état des cartes : les resets
    et changements de batterie décalent le niveau reçu), ou médiane du passage lui-même (« passage ») ;
  - validation IMBRIQUÉE « laisser un passage de côté » : pour chaque passage de test, la configuration
    (features × normalisation × modèle) est choisie sur les AUTRES passages seulement -> chiffre honnête.

Durée d'arrêt : le passage mystère a des arrêts de 10 s (contre 15 s en entraînement). Les arrêts de TEST sont
donc coupés à 10 s, pour mesurer exactement la situation du test réel.

    python -m skeleton.localisation_rapport
    python -m skeleton.localisation_rapport --data <...>/acquisition/data --campagne CLASSE_2026-12-07_S_milieu
"""
import argparse
import csv
import datetime as dt
import glob
import itertools
import json
import os
import sys
import warnings
import zlib

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)

from . import donnees as DN                                      # noqa: E402
from . import localisation as L                                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "results", "localisation_rapport.json")
OUT_CSV = os.path.join(HERE, "results", "localisation_mystere.csv")
FIG_DIR = os.path.join(HERE, "figures")
# Augmentation (fixée AVANT évaluation, 09/12) : copies de chaque passage d'entraînement avec le niveau
# de chaque RX décalé d'une constante tirée dans ±AUG["db"] dB (imite la dérive lente du gain d'une carte).
# Seule la colonne « niveau » dépend du gain : agitation et forme sont relatives au niveau moyen.
AUG = {"n": 0, "db": 2.0, "seed": 0}
N_VIDES = 3                  # nb de prises vides de référence (les plus récentes avant la prise)
VIDES_EXCLUS = set()      # prises vides invalides (ex. avant un réglage des antennes), --vides-exclus

GRID = L.GRID
ZONES = ["Z1", "Z2", "Z3", "Z4"]
ZONE_OF = {r: z for z, reps in {"Z1": ["A1", "A2", "B1", "B2"], "Z2": ["A3", "A4", "B3", "B4"],
                                "Z3": ["C3", "C4", "D3", "D4"], "Z4": ["C1", "C2", "D1", "D2"]}.items() for r in reps}
TEST_STOP_S = 10.0          # durée d'un arrêt dans le passage mystère
SKIP_S = 3.0                # début d'arrêt ignoré (stabilisation) ; 3 s pour garder 6 s utiles sur 10 s
MODELS = ["knn", "logreg", "foret", "svm"]
NORMS = ["vide", "passage"]
FEATS = ["niveau", "niveau+agitation", "complet"]


# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------
def take_date(d):
    with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
        return dt.datetime.strptime(json.load(f)["date"], "%Y%m%d_%H%M%S")


def vide_features(d):
    P = L.load_take(d)
    rows = L.read_labels(d)
    a, b = int(rows[0]["debut_ms"]), int(rows[-1]["fin_ms"])
    W = L.segment_features(P, a + L.REF_SKIP_S * 1000, b - 1000)
    return np.nanmedian(W, 0) if len(W) else None


def nearest_vides(camp_dir, when, max_min=45, n=None):
    """Prises « salle vide » de référence enregistrées dans les `max_min` minutes AVANT `when` (au plus n, les plus récentes)."""
    out = []
    for v in [t["dir"] for t in DN.takes(camp_dir) if DN.is_empty_reference(t)]:
        if DN.info(v)["nom"] in VIDES_EXCLUS:
            continue
        if os.path.exists(os.path.join(v, "summary.json")):
            t = take_date(v)
            if dt.timedelta(0) <= when - t <= dt.timedelta(minutes=max_min):
                out.append((t, v))
    return [v for _, v in sorted(out)[-(n or N_VIDES):]]


def stop_windows(P, rows, label, detail_ok):
    """Fenêtres de 2 s des arrêts -> X (n, d), étiquette (n,), n° d'arrêt (n,), décalage dans l'arrêt (n,)."""
    X, y, stop, off = [], [], [], []
    k = 0
    for r in rows:
        if r["etiquette"] != label or not detail_ok(r["detail"]):
            continue
        a, b = int(r["debut_ms"]), int(r["fin_ms"])
        t = a + SKIP_S * 1000
        while t + L.WIN_S * 1000 <= b - L.END_S * 1000:
            X.append(L.window_features(P, t, t + L.WIN_S * 1000))
            y.append(r["detail"])
            stop.append(k)
            off.append((t - a) / 1000.0)
            t += L.HOP_S * 1000
        k += 1
    return np.array(X), np.array(y), np.array(stop), np.array(off)


def load_pass(d, camp_dir, label="debout", detail_ok=lambda s: s in GRID):
    rows = L.read_labels(d)
    P = L.load_take(d)
    X, y, stop, off = stop_windows(P, rows, label, detail_ok)
    vides = nearest_vides(camp_dir, take_date(d))
    refs = [r for r in (vide_features(v) for v in vides) if r is not None]
    ref = np.nanmedian(refs, 0) if refs else None
    return {"dir": d, "id": "%s/%s" % (DN.name(camp_dir), DN.info(d)["nom"]),
            "X": X, "y": y, "stop": stop, "off": off, "ref_vide": ref,
            "vides": [DN.info(v)["nom"] for v in vides], "rx": sorted(P),
            "date": take_date(d).strftime("%H:%M")}


def level_cols(d):
    return np.arange(0, d, L.PER_RX)


def augmented(p, n=None, db=None, seed=None):
    """-> liste de (X décalé, décalages par RX) : n copies du passage p (niveau de chaque RX + constante)."""
    n = AUG["n"] if n is None else n
    db = AUG["db"] if db is None else db
    rng = np.random.default_rng([AUG["seed"] if seed is None else seed, zlib.crc32(p["id"].encode())])
    cols = level_cols(p["X"].shape[1])
    out = []
    for _ in range(n):
        off = rng.uniform(-db, db, len(cols))
        X = p["X"].copy()
        X[:, cols] += off
        out.append((X, off))
    return out


def normed(p, norm, X=None):
    X = p["X"] if X is None else X
    if norm == "vide":
        return X - p["ref_vide"] if p["ref_vide"] is not None else X
    if norm == "passage":                        # médiane du passage : retire la dérive commune à tout le passage
        return X - np.nanmedian(X, 0)
    return X


# --------------------------------------------------------------------------
# Modèles / prédiction par arrêt
# --------------------------------------------------------------------------
def make_model(name):
    if name == "svm":
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                             SVC(C=1.0, gamma="scale", probability=True, random_state=0))
    return L.make_model(name)


def fit(passes, cfg):
    feats, norm, name = cfg
    Xs, ys = [], []
    for p in passes:
        Xs.append(L.select(normed(p, norm), feats)), ys.append(p["y"])
        for Xa, _ in augmented(p):
            Xs.append(L.select(normed(p, norm, Xa), feats)), ys.append(p["y"])
    X, y = np.concatenate(Xs), np.concatenate(ys)
    return make_model(name).fit(X, y)


def proba16(model, X):
    P = np.zeros((len(X), 16))
    P[:, [GRID.index(c) for c in model.classes_]] = model.predict_proba(X)
    return P


def predict_stops(model, p, cfg, test_cut=True):
    """-> probas par fenêtre (n, 16), masque des fenêtres gardées, probas par arrêt (k, 16), vérité par arrêt."""
    feats, norm, _ = cfg
    keep = p["off"] + L.WIN_S <= TEST_STOP_S - L.END_S if test_cut else np.ones(len(p["X"]), bool)
    Pw = proba16(model, L.select(normed(p, norm), feats)[keep])
    st = p["stop"][keep]
    stops = np.unique(st)
    Ps = np.array([Pw[st == s].mean(0) for s in stops])
    ys = np.array([p["y"][keep][st == s][0] for s in stops])
    return Pw, keep, Ps, ys


def zone_proba(P16):
    return np.stack([P16[:, [GRID.index(r) for r in GRID if ZONE_OF[r] == z]].sum(1) for z in ZONES], 1)


def score(y, P):
    """Critère de sélection : exactitude par arrêt puis AUC (départage)."""
    from sklearn.metrics import roc_auc_score
    acc = float(np.mean(np.array(GRID)[P.argmax(1)] == y))
    try:
        auc = roc_auc_score(y, P[:, [GRID.index(c) for c in sorted(set(y))]] / 1.0, multi_class="ovr",
                            labels=sorted(set(y))) if len(set(y)) > 2 else 0.5
    except ValueError:
        auc = 0.5
    return acc, auc


def lopo(passes, cfg):
    """Laisser un passage de côté -> probas par arrêt concaténées."""
    ys, Ps = [], []
    for i in range(len(passes)):
        m = fit([p for j, p in enumerate(passes) if j != i], cfg)
        _, _, P, y = predict_stops(m, passes[i], cfg)
        Ps.append(P), ys.append(y)
    return np.concatenate(ys), np.concatenate(Ps)


CONFIGS = list(itertools.product(FEATS, NORMS, MODELS))


def best_config(passes):
    res = {}
    for cfg in CONFIGS:
        y, P = lopo(passes, cfg)
        res[cfg] = score(y, P)
    return max(res, key=lambda c: res[c]), res


# --------------------------------------------------------------------------
# Statistiques
# --------------------------------------------------------------------------
def auc_ovr(y, P, labels):
    """AUC un-contre-tous moyennée sur les classes présentes (et absentes d'au moins un exemple)."""
    from sklearn.metrics import roc_auc_score
    a = [roc_auc_score(y == c, P[:, i]) for i, c in enumerate(labels) if 0 < np.sum(y == c) < len(y)]
    return float(np.mean(a)) if a else float("nan")


def full_stats(y, P16):
    from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, top_k_accuracy_score)
    pred = np.array(GRID)[P16.argmax(1)]
    zt = np.array([ZONE_OF[r] for r in y])
    PZ = zone_proba(P16)
    zp = np.array(ZONES)[PZ.argmax(1)]
    err = np.linalg.norm(np.array([L.grid_xy(a) - L.grid_xy(b) for a, b in zip(y, pred)]), axis=1)
    return {
        "n": int(len(y)),
        "repere": {
            "exactitude": float(np.mean(pred == y)),
            "top3": float(top_k_accuracy_score(y, P16, k=3, labels=GRID)),
            "roc_auc_macro_ovr": auc_ovr(y, P16, GRID),
            "erreur_moy_cases": float(err.mean()), "erreur_med_cases": float(np.median(err)),
            "hasard_exactitude": 1 / 16,
            "matrice_confusion": confusion_matrix(y, pred, labels=GRID).tolist(),
            "rapport": classification_report(y, pred, labels=GRID, output_dict=True, zero_division=0),
        },
        "zone": {
            "exactitude": float(np.mean(zp == zt)),
            "roc_auc_macro_ovr": auc_ovr(zt, PZ, ZONES),
            "roc_auc_par_zone": {z: float(roc_auc_score(zt == z, PZ[:, i])) for i, z in enumerate(ZONES)
                                 if 0 < np.sum(zt == z) < len(zt)},
            "hasard_exactitude": 1 / 4,
            "matrice_confusion": confusion_matrix(zt, zp, labels=ZONES).tolist(),
            "rapport": classification_report(zt, zp, labels=ZONES, output_dict=True, zero_division=0),
        },
    }


def print_stats(title, s):
    r, z = s["repere"], s["zone"]
    print("\n" + title + " (%d arrêts)" % s["n"])
    print("  REPÈRE (16 classes) : exactitude %4.0f %%  (hasard 6 %%) · top-3 %3.0f %% · ROC AUC macro %.3f · "
          "erreur moy. %.2f cases (méd. %.2f)" % (100 * r["exactitude"], 100 * r["top3"], r["roc_auc_macro_ovr"],
                                                 r["erreur_moy_cases"], r["erreur_med_cases"]))
    print("  ZONE   (4 classes)  : exactitude %4.0f %%  (hasard 25 %%) · ROC AUC macro %.3f  [%s]" % (
        100 * z["exactitude"], z["roc_auc_macro_ovr"],
        " ".join("%s %.2f" % (k, v) for k, v in z["roc_auc_par_zone"].items())))
    print("  Matrice de confusion ZONES (lignes = vrai, colonnes = prédit) :")
    print("        " + " ".join("%4s" % c for c in ZONES))
    for name, row in zip(ZONES, z["matrice_confusion"]):
        print("    %-3s " % name + " ".join("%4d" % v for v in row))
    print("  Matrice de confusion REPÈRES :")
    print("       " + "".join("%3s" % c for c in GRID))
    for name, row in zip(GRID, r["matrice_confusion"]):
        print("    %-2s " % name + "".join("%3s" % (v if v else ".") for v in row))
    print("  Par zone : " + " · ".join("%s P %.2f R %.2f F1 %.2f" % (
        k, z["rapport"][k]["precision"], z["rapport"][k]["recall"], z["rapport"][k]["f1-score"]) for k in ZONES))


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
INK, INK2, GRIDC, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)


def fig_confusion(M, labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    M = np.array(M)
    cmap = LinearSegmentedColormap.from_list("bleu", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0f4a96"])
    n = len(labels)
    fig, ax = plt.subplots(figsize=(1.0 + 0.42 * n, 0.8 + 0.42 * n) if n > 4 else (4.6, 4.2), dpi=150)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=max(1, M.max()))
    for i in range(n):
        for j in range(n):
            if M[i, j]:
                ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=8 if n > 4 else 11,
                        color="#ffffff" if M[i, j] > 0.55 * M.max() else INK)
    ax.set_xticks(range(n), labels)
    ax.set_yticks(range(n), labels)
    ax.set_xlabel("prédit", color=INK2)
    ax.set_ylabel("vrai", color=INK2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xticks(np.arange(-.5, n), minor=True)
    ax.set_yticks(np.arange(-.5, n), minor=True)
    ax.grid(which="minor", color=GRIDC, linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_roc(y, P16, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, roc_curve
    zt = np.array([ZONE_OF[r] for r in y])
    PZ = zone_proba(P16)
    fig, ax = plt.subplots(figsize=(5.4, 4.8), dpi=150)
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--")
    for i, z in enumerate(ZONES):
        f, t, _ = roc_curve(zt == z, PZ[:, i])
        ax.plot(f, t, color=SERIES[i], linewidth=2, label="%s (AUC %.2f)" % (z, auc(f, t)))
    Y = np.array([[r == g for g in GRID] for r in y], float)          # micro-moyenne 16 repères
    f, t, _ = roc_curve(Y.ravel(), P16.ravel())
    ax.plot(f, t, color=INK, linewidth=2, linestyle=":", label="16 repères, micro (AUC %.2f)" % auc(f, t))
    ax.set_xlabel("taux de faux positifs", color=INK2)
    ax.set_ylabel("taux de vrais positifs", color=INK2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.grid(color=GRIDC, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_mystere(rows, path):
    """Carte 4×4 : numéro d'ordre de chaque position mystère sur la case prédite."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=150)
    zc = {"Z1": "#cce3fd", "Z2": "#fde3cc", "Z3": "#ccf1e8", "Z4": "#fdf0c7"}
    for r in GRID:
        x, y = L.grid_xy(r)
        ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, facecolor=zc[ZONE_OF[r]], edgecolor="#ffffff", lw=2))
        ax.text(x - .44, y + .44, r, fontsize=7, color=INK2, va="top")
    cell = {}
    for row in rows:
        cell.setdefault(row["repere_predit"], []).append(row["position"])
    for r, pos in cell.items():
        x, y = L.grid_xy(r)
        ax.text(x, y, "\n".join(", ".join(pos[i:i + 3]) for i in range(0, len(pos), 3)),
                ha="center", va="center", fontsize=10, color=INK, fontweight="bold")
    for name, (x, y) in {"RX1": (-.5, -.5), "RX2": (-.5, 3.5), "RX3": (3.5, 3.5), "RX4": (3.5, -.5)}.items():
        ax.plot(x, y, "s", color=INK, ms=7)
        ax.text(x, y + (.18 if y > 0 else -.18), name, ha="center", va="center", fontsize=8, color=INK)
    ax.plot(1.5, 1.5, "^", color=INK, ms=8)
    ax.text(1.5, 1.3, "S", ha="center", va="top", fontsize=8, color=INK)
    ax.set_xlim(-.8, 3.8)
    ax.set_ylim(-.8, 3.8)
    ax.set_xticks(range(4), list("ABCD"))
    ax.set_yticks(range(4), ["1", "2", "3", "4"])
    ax.set_aspect("equal")
    ax.set_title("Passage mystère : case prédite de chaque position (n° d'ordre)", color=INK, fontsize=10, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=L.DATA, help="dossier acquisition/data")
    ap.add_argument("--campagne", default="CLASSE_2026-12-07_S_milieu")
    ap.add_argument("--passages", nargs="*", default=None,
                    help="passages d'entraînement (nom du dossier, ex. localisation_001 ou ordre1_001) ; "
                         "défaut : tous les passages 16 repères de la séance")
    ap.add_argument("--mystere", default=None,
                    help="passage à l'aveugle (nom du dossier) ; défaut : le passage positions-aveugle de la séance")
    ap.add_argument("--verite", default=None,
                    help="vraies cases du passage mystère, dans l'ordre 01..16 (ex. « D1,B1,B2,... »), "
                         "ou fichier CSV avec colonnes position,repere")
    ap.add_argument("--vides-exclus", default="",
                    help="prises salle vide à ne pas prendre comme référence (ex. « vide_002,vide_003 » : "
                         "enregistrées avant une réorientation des antennes)")
    ap.add_argument("--augmenter", type=int, default=0,
                    help="nb de copies décalées par passage d'entraînement (0 = pas d'augmentation)")
    ap.add_argument("--decalage-db", type=float, default=2.0, help="augmentation : décalage max par RX (dB)")
    ap.add_argument("--n-vides", type=int, default=3,
                    help="nb de prises salle vide de référence (1 = seulement la plus récente avant la prise)")
    ap.add_argument("--config", default="",
                    help="impose une config « features/normalisation/modèle » (ex. complet/vide/logreg) au lieu de la choisir")
    ap.add_argument("--suffixe", default="", help="ajouté au nom des sorties (variantes)")
    a = ap.parse_args()
    global OUT_JSON, OUT_CSV, FIG_DIR, N_VIDES
    AUG.update(n=a.augmenter, db=a.decalage_db)
    N_VIDES = a.n_vides
    if a.config:
        global CONFIGS
        CONFIGS = [tuple(a.config.split("/"))]
    VIDES_EXCLUS.update(v.strip() for v in a.vides_exclus.split(",") if v.strip())
    verite = None
    if a.verite:
        if os.path.exists(a.verite):
            with open(a.verite, encoding="utf-8") as f:
                verite = {"%02d" % int(r["position"]): r["repere"].strip().upper() for r in csv.DictReader(f)}
        else:
            cells = [c.strip().upper() for c in a.verite.replace(";", ",").split(",") if c.strip()]
            verite = {"%02d" % (i + 1): c for i, c in enumerate(cells)}
        bad = [c for c in verite.values() if c not in GRID]
        if bad:
            raise SystemExit("--verite : cases inconnues %s (attendu A1..D4)" % bad)

    camp = DN.resolve(a.campagne, a.data)
    if DN.name(camp) != DN.name(DN.resolve("CLASSE_2026-12-07_S_milieu", a.data)):
        suf = "_" + DN.name(camp).replace("/", "_").replace("\\", "_")     # ne pas écraser le rapport du 07/12
        OUT_JSON = OUT_JSON.replace(".json", suf + ".json")
        OUT_CSV = OUT_CSV.replace(".csv", suf + ".csv")
        FIG_DIR = os.path.join(FIG_DIR, "localisation" + suf)
    if a.suffixe:
        OUT_JSON = OUT_JSON.replace(".json", "_" + a.suffixe + ".json")
        OUT_CSV = OUT_CSV.replace(".csv", "_" + a.suffixe + ".csv")
        FIG_DIR = FIG_DIR + "_" + a.suffixe
    print("Chargement (%s) :" % camp)
    T = DN.takes(camp)
    loc = [t for t in T if t["activite"] == "localisation"]
    if a.passages:
        loc = [t for t in T if t["nom"] in a.passages or os.path.basename(t["ancien_chemin"]) in a.passages]
    if len(loc) < 2:
        raise SystemExit("il faut au moins 2 passages de localisation (16 repères) dans %s" % camp)
    if a.mystere:
        myst_t = [t for t in T if a.mystere in (t["nom"], os.path.basename(t["ancien_chemin"]))]
    else:
        myst_t = [t for t in T if t["activite"] == "positions-aveugle"]
    if not myst_t:
        print("  (pas encore de passage à l'aveugle dans cette séance : partie « mystère » sautée)")
    passes = []
    for t in loc:
        p = load_pass(t["dir"], camp)
        passes.append(p)
        print("  %-45s %s  %4d fenêtres, %2d arrêts · RX %s · vides de référence : %s"
              % (p["id"], p["date"], len(p["X"]), len(set(p["stop"])), ",".join(p["rx"]), ", ".join(p["vides"])))
    myst = load_pass(myst_t[0]["dir"], camp, label="position", detail_ok=lambda s: s.isdigit()) if myst_t else None
    if myst and verite is None and os.path.exists(os.path.join(myst_t[0]["dir"], "verite.csv")):
        with open(os.path.join(myst_t[0]["dir"], "verite.csv"), encoding="utf-8") as f:
            verite = {"%02d" % int(r["position"]): r["repere"].strip().upper() for r in csv.DictReader(f)}
        print("  vérité du passage à l'aveugle : verite.csv du dossier")
    if myst:
        print("  %-45s %s  %4d fenêtres, %2d positions · RX %s · vides de référence : %s"
              % (myst["id"], myst["date"], len(myst["X"]), len(set(myst["stop"])), ",".join(myst["rx"]),
                 ", ".join(myst["vides"])))

    # 1) Validation IMBRIQUÉE (le chiffre honnête) : config choisie sans voir le passage de test
    print("\nValidation imbriquée : %d configurations (features × normalisation × modèle) testées par pli..."
          % len(CONFIGS))
    ys, Ps, chosen = [], [], {}
    for i, p in enumerate(passes):
        others = [q for j, q in enumerate(passes) if j != i]
        cfg, _ = best_config(others)
        m = fit(others, cfg)
        _, _, P, y = predict_stops(m, p, cfg)
        ys.append(y), Ps.append(P)
        chosen[p["id"]] = "/".join(cfg)
        print("  test %-40s config choisie sur les autres   : %-40s exactitude %3.0f %%"
              % (p["id"], "/".join(cfg), 100 * np.mean(np.array(GRID)[P.argmax(1)] == y)))
    y_nest, P_nest = np.concatenate(ys), np.concatenate(Ps)
    s_nest = full_stats(y_nest, P_nest)
    print_stats("=== RÉSULTAT HONNÊTE : validation imbriquée, laisser un passage de côté, arrêts coupés à 10 s ===",
                s_nest)

    # 2) Config finale (choisie sur les 3 passages) -> stats LOPO (légèrement optimistes) + modèle final
    cfg, allres = best_config(passes)
    y_lo, P_lo = lopo(passes, cfg)
    s_lo = full_stats(y_lo, P_lo)
    print_stats("=== Config finale %s : laisser un passage de côté (choisie sur ces mêmes plis -> optimiste) ==="
                % "/".join(cfg), s_lo)
    top = sorted(allres.items(), key=lambda kv: kv[1], reverse=True)[:8]
    print("\n  Meilleures configurations (laisser un passage de côté, par arrêt) :")
    for c, (acc, auc) in top:
        print("    %-40s exactitude %3.0f %%  AUC %.3f" % ("/".join(c), 100 * acc, auc))

    rows, s_myst = [], None
    if myst:
        # 3) Passage mystère : modèle final entraîné sur les 3 passages
        from scipy.optimize import linear_sum_assignment
        m = fit(passes, cfg)
        _, keep, Pm, pos = predict_stops(m, myst, cfg, test_cut=False)
        r_, c_ = linear_sum_assignment(-np.log(Pm + 1e-6))          # hypothèse « 16 cases toutes différentes »
        assign = dict(zip(r_, np.array(GRID)[c_]))
        rows = []
        for k in range(len(pos)):
            o = np.argsort(-Pm[k])
            PZ = zone_proba(Pm[k:k + 1])[0]
            rows.append({"position": pos[k], "repere_predit": GRID[o[0]], "confiance": round(float(Pm[k, o[0]]), 3),
                         "zone_predite": ZONES[int(PZ.argmax())], "confiance_zone": round(float(PZ.max()), 3),
                         "top3": " ".join("%s(%.2f)" % (GRID[j], Pm[k, j]) for j in o[:3]),
                         "si_16_cases_differentes": assign[k]})
        print("\n=== PASSAGE MYSTÈRE (%s, modèle %s) ===" % (myst["id"], "/".join(cfg)))
        print("  pos  repère  conf.  zone  conf.  top-3                         si 16 cases différentes")
        for r in rows:
            print("  %-4s %-6s %5.2f  %-4s %5.2f   %-30s %s" % (r["position"], r["repere_predit"], r["confiance"],
                                                             r["zone_predite"], r["confiance_zone"], r["top3"],
                                                             r["si_16_cases_differentes"]))
        print("  cases distinctes prédites : %d / 16" % len({r["repere_predit"] for r in rows}))

        if verite:
            k = np.array([q in verite for q in pos])
            y_m = np.array([verite[q] for q in pos[k]])
            for r in rows:
                r["verite"] = verite.get(r["position"], "")
            s_myst = full_stats(y_m, Pm[k])
            print_stats("=== TEST RÉEL : PASSAGE MYSTÈRE vs vérité (modèle entraîné sur tous les passages) ===", s_myst)
            if len(set(verite.values())) == 16:
                acc_h = np.mean([assign[i] == verite[q] for i, q in enumerate(pos) if q in verite])
                print("  avec l'hypothèse « 16 cases différentes » (assignation unique) : exactitude %.0f %%" % (100 * acc_h))

    # Sorties
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    figs = {
        "confusion_reperes": os.path.join(FIG_DIR, "loc_confusion_reperes.png"),
        "confusion_zones": os.path.join(FIG_DIR, "loc_confusion_zones.png"),
        "roc": os.path.join(FIG_DIR, "loc_roc.png"),
        "mystere": os.path.join(FIG_DIR, "loc_mystere.png"),
    }
    fig_confusion(s_nest["repere"]["matrice_confusion"], GRID,
                  "Repères — validation imbriquée (exactitude %.0f %%)" % (100 * s_nest["repere"]["exactitude"]),
                  figs["confusion_reperes"])
    fig_confusion(s_nest["zone"]["matrice_confusion"], ZONES,
                  "Zones — exactitude %.0f %%" % (100 * s_nest["zone"]["exactitude"]), figs["confusion_zones"])
    fig_roc(y_nest, P_nest, "ROC — validation imbriquée, par arrêt", figs["roc"])
    if rows:
        fig_mystere(rows, figs["mystere"])
    else:
        figs.pop("mystere")
    if s_myst:
        figs["mystere_confusion_reperes"] = os.path.join(FIG_DIR, "loc_mystere_confusion_reperes.png")
        figs["mystere_confusion_zones"] = os.path.join(FIG_DIR, "loc_mystere_confusion_zones.png")
        figs["mystere_roc"] = os.path.join(FIG_DIR, "loc_mystere_roc.png")
        fig_confusion(s_myst["repere"]["matrice_confusion"], GRID, "Mystère — repères (exactitude %.0f %%)"
                      % (100 * s_myst["repere"]["exactitude"]), figs["mystere_confusion_reperes"])
        fig_confusion(s_myst["zone"]["matrice_confusion"], ZONES, "Mystère — zones (exactitude %.0f %%)"
                      % (100 * s_myst["zone"]["exactitude"]), figs["mystere_confusion_zones"])
        fig_roc(y_m, Pm[k], "ROC — passage mystère", figs["mystere_roc"])
    if rows:
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"campagne": a.campagne, "passages": [p["id"] for p in passes],
                   "vides_exclus": sorted(VIDES_EXCLUS), "n_vides": N_VIDES, "augmentation": dict(AUG), "vides_reference": {p["id"]: p["vides"] for p in passes + ([myst] if myst else [])},
                   "arret_test_s": TEST_STOP_S, "debut_arret_ignore_s": SKIP_S, "fenetre_s": L.WIN_S,
                   "validation_imbriquee": {"configs_choisies": chosen, "stats": s_nest},
                   "config_finale": "/".join(cfg),
                   "laisser_un_passage_config_finale": s_lo,
                   "classement_configs": [{"config": "/".join(c), "exactitude": v[0], "auc": v[1]}
                                          for c, v in sorted(allres.items(), key=lambda kv: kv[1], reverse=True)],
                   "mystere": rows, "mystere_stats": s_myst, "figures": figs}, f, indent=1, ensure_ascii=False)
    print("\n-> %s\n-> %s\n-> %s" % (OUT_JSON, OUT_CSV, "\n-> ".join(figs.values())))


if __name__ == "__main__":
    main()
