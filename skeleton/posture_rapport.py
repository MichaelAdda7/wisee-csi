# -*- coding: utf-8 -*-
"""
MODÈLE DE POSTURE (SkeletonTCN : vide / debout / assis / marche / chute / au sol) sur la campagne « S au milieu »
du 07/12 : affinage + rapport complet (accord, matrice de confusion, ROC AUC, chutes détectées, fausses alertes).

Données (toutes les prises étiquetées de la campagne, labels.csv de enregistrer_classe.py) :
  09_prises (P1, P2, P3, vide), 01_vide, 02_localisation, 11_positions_aveugle
  correspondances : allonge -> au_sol, position -> debout, deplacement -> marche (finetune.ALIASES) ;
  transitions s_asseoir / se_lever / s_allonger : non étiquetées (ignorées à l'entraînement et au score).

Évaluation honnête : LAISSER UN SUJET DE CÔTÉ (P1 / P2 / P3 ; les pièces vides sont réparties entre les plis).
Chaque pli : affinage du modèle de base sans le sujet, puis REJEU EN DIRECT (même moteur que le dashboard,
LiveClassifier) sur les prises du sujet. Comparaison au modèle de base (avant affinage).
Puis affinage final sur tout -> checkpoints/skeleton_tcn_posture.pt (utilisé par le dashboard direct).

    python -m skeleton.posture_rapport --data <...>/acquisition/data [--steps 800]
"""
import argparse
import collections
import json
import os
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")

from . import config as cfg                                         # noqa: E402
from . import donnees as DN                                         # noqa: E402
from . import finetune as FT                                        # noqa: E402
from .infer import DEFAULT_CKPT, load_model                         # noqa: E402
from .live import LiveClassifier, replay                            # noqa: E402
from .session import REACTION_S, expected_ok                        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CKPT = os.path.join(HERE, "checkpoints", "skeleton_tcn_posture.pt")
OUT_JSON = os.path.join(HERE, "results", "posture_rapport.json")
FIG_DIR = os.path.join(HERE, "figures")
GROUPS = cfg.GROUPS
HOP_S = 0.25


def subject_of(d):
    """Sujet d'une prise (chemin COMPLET) : P1.., « vide » (salle vide) ou « inconnu » (personne non renseignée).
    Lit protocole.json (nouvelle organisation) ou le chemin (ancienne) : donnees.info."""
    return DN.info(d)["sujet"]


def collect(camp):
    """Prises étiquetées de la séance (ancienne ou nouvelle organisation), sans les tests et les tests à l'aveugle."""
    T = [t for t in DN.takes(camp) if t["activite"] not in DN.NOT_TRAINING and FT.read_meta(t["dir"]) is not None]
    return [t["dir"] for t in sorted(T, key=_order)]


_OLD_ORDER = ["09_prises", "01_vide", "02_localisation", "11_positions_aveugle"]


def _order(t):
    """Ordre des prises de l'ancienne organisation (09_prises, 01_vide, 02_localisation, 11_...) : les plis
    (prises vides réparties par vides[i::3]) restent identiques quelle que soit l'organisation des dossiers."""
    old = (t["ancien_chemin"] or t["dir"]).replace("\\", "/")
    parts = old.split("/")
    k = next((i for i, b in enumerate(_OLD_ORDER) if b in parts), len(_OLD_ORDER))
    tail = "/".join(parts[parts.index(_OLD_ORDER[k]):]) if k < len(_OLD_ORDER) else old
    return (k, tail)


def replay_take(model, s):
    """Rejeu en direct d'une prise -> liste (t, état prédit, probas, vérité ou None, segment) + alertes."""
    raw = {}
    for n in cfg.RX_NAMES:
        p = os.path.join(s["dir"], n + ".csv")
        if os.path.exists(p) and os.path.getsize(p) > 0:
            a = np.loadtxt(p, delimiter=",", dtype=np.int64, ndmin=2)
            raw[n] = (a[:, 0], a[:, 1:129].astype(np.int16))
    segs = s["meta"]["consignes"]
    seq = {"rx": raw, "t0_ms": s["meta"]["t0_ms"], "duration": segs[-1][1]}
    out, alerts = [], []
    for p in replay(seq, LiveClassifier(model), hop_s=HOP_S, realtime=False):
        if p["evenement"] and p["evenement"]["type"] == "alerte_chute":
            alerts.append(p["t"])
        if p["etat"] == "analyse":
            continue
        seg = next((g for g in segs if g[0] <= p["t"] < g[1]), None)
        truth = seg[2] if seg is not None and p["t"] - seg[0] >= REACTION_S else None
        out.append((p["t"], p["etat"], np.array([p["probs"][g] for g in GROUPS]), truth))
    fall = next((g for g in segs if g[2] == "chute"), None)
    return {"pred": out, "alerts": alerts, "fall": fall, "dur": segs[-1][1]}


def stats(results):
    from sklearn.metrics import confusion_matrix, roc_auc_score
    y, yp, P, ok = [], [], [], []
    falls = detected = false_alarms = 0
    dur_nofall = 0.0
    per_take = []
    for name, r in results:
        for t, e, p, truth in r["pred"]:
            if truth is None:
                continue
            y.append(truth), yp.append(e), P.append(p), ok.append(expected_ok(e, truth))
        if r["fall"] is not None:
            falls += 1
            hit = any(t >= r["fall"][0] - 0.5 for t in r["alerts"])
            detected += hit
            false_alarms += sum(1 for t in r["alerts"] if t < r["fall"][0] - 0.5)
            dur_nofall += r["fall"][0]
        else:
            false_alarms += len(r["alerts"])
            dur_nofall += r["dur"]
        tk = [(e, truth) for _, e, _, truth in r["pred"] if truth is not None]
        per_take.append({"prise": name, "accord": round(float(np.mean([expected_ok(e, g) for e, g in tk])), 3)
                         if tk else None, "alertes": len(r["alerts"]),
                         "chute_detectee": (any(t >= r["fall"][0] - 0.5 for t in r["alerts"]) if r["fall"] else None)})
    y, yp, P = np.array(y), np.array(yp), np.array(P)
    present = [g for g in GROUPS if (y == g).any()]
    auc = {g: float(roc_auc_score(y == g, P[:, GROUPS.index(g)])) for g in present if 0 < (y == g).sum() < len(y)}
    rec = {g: float(np.mean([expected_ok(e, g) for e in yp[y == g]])) for g in present}
    prec = {g: float(np.mean(y[yp == g] == g)) if (yp == g).any() else None for g in GROUPS}
    return {"n_pas": int(len(y)), "accord": float(np.mean(ok)), "rappel_par_etat": rec, "precision_par_etat": prec,
            "roc_auc_par_etat": auc, "roc_auc_macro": float(np.mean(list(auc.values()))),
            "matrice_confusion": confusion_matrix(y, yp, labels=GROUPS).tolist(),
            "chutes": falls, "chutes_detectees": int(detected),
            "fausses_alertes": int(false_alarms), "fausses_alertes_par_heure": float(false_alarms / max(dur_nofall, 1) * 3600),
            "par_prise": per_take}


def print_stats(title, s):
    print("\n" + title + " (%d pas de %.2f s)" % (s["n_pas"], HOP_S))
    print("  accord %.0f %% · ROC AUC macro %.3f · chutes détectées %d/%d · fausses alertes %d (%.1f /h)"
          % (100 * s["accord"], s["roc_auc_macro"], s["chutes_detectees"], s["chutes"], s["fausses_alertes"],
             s["fausses_alertes_par_heure"]))
    print("  %-8s %8s %10s %8s" % ("état", "rappel", "précision", "AUC"))
    for g in GROUPS:
        if g in s["rappel_par_etat"]:
            pr = s["precision_par_etat"][g]
            print("  %-8s %7.0f%% %9s %8s" % (g, 100 * s["rappel_par_etat"][g], "%.0f%%" % (100 * pr) if pr is not None else "-",
                                              "%.3f" % s["roc_auc_par_etat"][g] if g in s["roc_auc_par_etat"] else "-"))
    print("  matrice de confusion (lignes = vrai, colonnes = prédit) :")
    print("  %-8s" % "" + "".join("%8s" % g for g in GROUPS))
    for g, row in zip(GROUPS, s["matrice_confusion"]):
        if sum(row):
            print("  %-8s" % g + "".join("%8d" % v for v in row))


def figures(s, y_true_probs, tag):
    from .localisation_rapport import fig_confusion
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, roc_curve
    fig_confusion(s["matrice_confusion"], GROUPS, "Posture — un sujet de côté (accord %.0f %%)" % (100 * s["accord"]),
                  os.path.join(FIG_DIR, "posture_confusion%s.png" % tag))
    y, P = y_true_probs
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647", "#6a4ce2"]
    fig, ax = plt.subplots(figsize=(5.4, 4.8), dpi=150)
    ax.plot([0, 1], [0, 1], color="#c2c2c2", lw=1, ls="--")
    for i, g in enumerate(GROUPS):
        if 0 < (y == g).sum() < len(y):
            f, t, _ = roc_curve(y == g, P[:, i])
            ax.plot(f, t, color=cols[i], lw=2, label="%s (AUC %.2f)" % (g, auc(f, t)))
    ax.set_xlabel("taux de faux positifs", color="#666666")
    ax.set_ylabel("taux de vrais positifs", color="#666666")
    ax.set_title("ROC posture — un sujet de côté", color="#191919", fontsize=11, loc="left")
    ax.grid(color="#e7e7e7", lw=.6)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "posture_roc%s.png" % tag))
    plt.close(fig)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(HERE, "..", "acquisition", "data"))
    ap.add_argument("--campagne", default="CLASSE_2026-12-07_S_milieu")
    ap.add_argument("--base", default=DEFAULT_CKPT)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--sans-final", action="store_true", help="ne pas entraîner le modèle final")
    a = ap.parse_args()
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) // 2)))       # cœurs physiques : évite la surcharge

    camp = DN.resolve(a.campagne, a.data)
    dirs = collect(camp)
    t0 = time.time()
    sessions = [FT.load_session(d) for d in dirs]
    for s in sessions:
        s["sujet"] = subject_of(s["dir"])
        s["nom"] = os.path.relpath(s["dir"], camp).replace("\\", "/")
    cnt = collections.Counter(s["sujet"] for s in sessions)
    lab = collections.Counter()
    for s in sessions:
        for g, n in zip(*np.unique(s["y"][s["y"] >= 0], return_counts=True)):
            lab[GROUPS[g]] += n / cfg.FS
    print("%d prises chargées en %.0f s · par sujet %s" % (len(sessions), time.time() - t0, dict(cnt)))
    print("secondes étiquetées par état : %s" % ", ".join("%s %.0f" % (g, lab[g]) for g in GROUPS))

    vides = [s for s in sessions if s["sujet"] == "vide"]
    folds = {p: [s for s in sessions if s["sujet"] == p] + vides[i::3] for i, p in enumerate(["P1", "P2", "P3"])}
    base = load_model(a.base)
    res_after, res_before = [], []
    for p, test in folds.items():
        train = [s for s in sessions if s not in test]
        t1 = time.time()
        m, _ = FT.finetune(a.base, train, a.steps, a.lr)
        m.eval()
        for s in test:
            res_after.append((s["nom"], replay_take(m, s)))
            res_before.append((s["nom"], replay_take(base, s)))
        acc = np.mean([expected_ok(e, g) for _, r in res_after[-len(test):] for _, e, _, g in r["pred"] if g])
        print("  pli « %s de côté » : %d prises de test, %d d'entraînement · accord %.0f %% · %.0f s"
              % (p, len(test), len(train), 100 * acc, time.time() - t1), flush=True)

    s_before, s_after = stats(res_before), stats(res_after)
    print_stats("=== AVANT affinage (modèle de base %s) ===" % os.path.basename(a.base), s_before)
    print_stats("=== APRÈS affinage — un sujet de côté (résultat honnête) ===", s_after)
    for p in ("P1", "P2", "P3"):
        sp = stats([(n, r) for n, r in res_after if n.split("/")[-2:-1] == [p] or "/%s/" % p in n])
        print("  sujet %s : accord %.0f %% · chutes détectées %d/%d · fausses alertes %d"
              % (p, 100 * sp["accord"], sp["chutes_detectees"], sp["chutes"], sp["fausses_alertes"]))

    os.makedirs(FIG_DIR, exist_ok=True)
    y = np.array([g for _, r in res_after for _, _, _, g in r["pred"] if g])
    P = np.array([pp for _, r in res_after for _, _, pp, g in r["pred"] if g])
    figures(s_after, (y, P), "")
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"campagne": a.campagne, "prises": [s["nom"] for s in sessions], "steps": a.steps,
                   "evaluation": "laisser un sujet de côté (P1/P2/P3), rejeu en direct LiveClassifier, pas %.2f s" % HOP_S,
                   "avant": s_before, "apres": s_after}, f, indent=1, ensure_ascii=False)
    print("-> %s\n-> %s" % (OUT_JSON, os.path.join(FIG_DIR, "posture_confusion.png / posture_roc.png")))

    if not a.sans_final:
        t1 = time.time()
        m, b = FT.finetune(a.base, sessions, a.steps, a.lr)
        torch.save({"state_dict": m.state_dict(), "channel_mask": m.channel_mask,
                    "config": dict(b.get("config", {}), affine_sur=[s["nom"] for s in sessions],
                                   base=os.path.basename(a.base), campagne=a.campagne, steps=a.steps)}, OUT_CKPT)
        print("modèle final (%d prises, %.0f s) -> %s" % (len(sessions), time.time() - t1, OUT_CKPT))


if __name__ == "__main__":
    main()
