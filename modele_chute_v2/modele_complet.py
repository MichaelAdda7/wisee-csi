"""
Modèle complet : état de la pièce + alerte chute, en un seul fichier (modele_complet_v1.joblib).

    1. État, toutes les 0,5 s sur les 3 dernières secondes : vide / immobile / mouvement
       (énergie du mouvement par sous-porteuse et par RX, forêt aléatoire), puis LISSAGE :
       vote majoritaire sur 5 fenêtres (2,5 s) pour éviter que l'état change toutes les 0,5 s.
       La chute compte ici comme « mouvement » : c'est le détecteur 2 qui s'en charge.
    2. Chute : détecteur dédié (train_chute.py) sur le profil d'énergie de 6 s, alerte si P ≥ seuil
       (0,3 par défaut : dans ce contexte, mieux vaut une fausse alarme qu'une chute ratée).

Données : séance du 07/12, émetteur S au milieu (acquisition/data/CLASSE_2026-12-07_S_milieu),
toutes les prises étiquetées : pièces vides, P1 / P2 / P3, debout, assis, marche, s'asseoir, se lever,
s'allonger, 32 chutes. Le 10/11 n'est pas utilisé : autre montage et 30-60 % de pertes, et la fusion
n'a rien apporté (train_posture_v3.py).
Debout / assis ne sont pas séparés : testé, au niveau du hasard (cf. README).

Évaluation : PERSONNE INCONNUE, chaque personne testée par un modèle entraîné sans elle
(les pièces vides sont réparties entre les personnes).

Usage :
    python modele_complet.py train   [--repo ../CSI_Prep_PFE]
    python modele_complet.py predict <prise_ou_dossier> [...] [--seuil 0.3]
"""
import argparse
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

import train_chute as C
from train_posture_v2 import SESSION, load_take, window_features

STATES = ["vide", "immobile", "mouvement"]
LABEL_MAP = {"vide": 0, "debout": 1, "assis": 1, "au_sol": 1, "allonge": 1,
             "marche": 2, "s_asseoir": 2, "se_lever": 2, "s_allonger": 2, "chute": 2}
FS, WIN_S, STEP_S, SMOOTH = 50, 3, 0.5, 5
SEUIL = 0.3  # privilégie la détection : mieux vaut une fausse alarme qu'une chute ratée
THRESHOLDS = [0.2, 0.25, 0.3, 0.4, 0.5, 0.6]
OUT = "modele_complet_v1.joblib"


def rf(**kw):
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, random_state=0, n_jobs=-1, **kw)


# --------------------------------------------------------------------------- fenêtres
def state_windows(amps):
    w, step = WIN_S * FS, int(STEP_S * FS)
    starts = list(range(0, len(amps[0]) - w + 1, step))
    return starts, np.array([window_features(amps, s, s + w) for s in starts]).reshape(len(starts), -1)


def smooth(pred, k=SMOOTH):
    """Vote majoritaire centré sur k fenêtres."""
    h = k // 2
    return np.array([np.bincount(pred[max(0, i - h):i + h + 1]).argmax() for i in range(len(pred))])


def fall_windows(amps):
    e = C.energy(amps)
    centres = list(range(C.W // 2, len(e) - C.W // 2 + 1, 2))
    return e, centres, np.array([C.features(e, c) for c in centres]).reshape(len(centres), -1)


def merge_alerts(times, proba, seuil):
    alerts = []
    for t, p in zip(times, proba):
        if p < seuil:
            continue
        if alerts and t - alerts[-1][2] <= 1.0:  # fenêtres voisines = une seule chute
            alerts[-1][2] = t
            if p > alerts[-1][1]:
                alerts[-1][:2] = [t, p]
        else:
            alerts.append([t, p, t])
    return [(t, p) for t, p, _ in alerts]


# --------------------------------------------------------------------------- statistiques
def binary_stats(name, y_true, score, thr):
    tn, fp, fn, tp = confusion_matrix(y_true, score >= thr, labels=[0, 1]).ravel()
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return [f"{name} : AUC {roc_auc_score(y_true, score):.3f}",
            f"  matrice au seuil {thr:g} (lignes = vrai, colonnes = prédit)   pas chute   chute",
            f"    pas chute {tn:>28} {fp:>7}",
            f"    chute     {fn:>28} {tp:>7}",
            f"  sensibilité (rappel) {sens:.3f} · spécificité {spec:.3f} · précision {prec:.3f} · "
            f"F1 {2 * prec * sens / max(prec + sens, 1e-9):.3f}"]


def fall_stats(takes, y_state, smo):
    """ROC / AUC / matrices de confusion de l'alerte chute (par prise et par fenêtre) + rapport d'état."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y_take = np.array([t["cls"] == "FA" for t in takes], int)
    s_take = np.array([t["pfall"].max() for t in takes])  # score d'une prise = P(chute) maximale
    ok = [t["yf"] >= 0 for t in takes]
    y_win = np.concatenate([t["yf"][k] for t, k in zip(takes, ok)])
    s_win = np.concatenate([t["pfall"][k] for t, k in zip(takes, ok)])

    lines = ["", "=== 3. ROC et matrices de confusion, personne inconnue ==="]
    lines += binary_stats(f"Alerte chute PAR PRISE ({y_take.sum()} chutes / {len(y_take) - y_take.sum()} sans)",
                          y_take, s_take, SEUIL)
    lines += binary_stats(f"Chute PAR FENÊTRE de 6 s ({y_win.sum()} chute / {len(y_win) - y_win.sum()} pas chute)",
                          y_win, s_win, SEUIL)
    lines += ["", "État lissé : précision / rappel / F1 par classe",
              classification_report(y_state, smo, target_names=STATES, digits=3)]
    cm = confusion_matrix(y_state, smo, labels=range(len(STATES)))
    lines.append("État lissé, matrice en % de chaque ligne (lignes = vrai) : " + " / ".join(STATES))
    lines += [f"  {s:>9} " + "  ".join(f"{v:5.1f}" for v in 100 * row / row.sum()) for s, row in zip(STATES, cm)]

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, yt, sc in [("par prise", y_take, s_take), ("par fenêtre de 6 s", y_win, s_win)]:
        fpr, tpr, thr = roc_curve(yt, sc)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(yt, sc):.3f})")
        k = np.argmin(np.abs(thr - SEUIL))
        ax.plot(fpr[k], tpr[k], "o", color=ax.lines[-1].get_color())
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="hasard")
    ax.set(xlabel="Taux de fausses alarmes (1 - spécificité)", ylabel="Taux de chutes détectées (sensibilité)",
           title=f"ROC alerte chute — personne inconnue\n(points : seuil {SEUIL:g})")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig("roc_chute_v1.png", dpi=150)
    lines.append("\nCourbe ROC : roc_chute_v1.png")
    return lines


# --------------------------------------------------------------------------- entraînement
def stack(sel, X, y):
    Xa = np.vstack([t[X] for t in sel])
    ya = np.concatenate([t[y] for t in sel])
    return Xa[ya >= 0], ya[ya >= 0]


def prepare(repo):
    """Charge toutes les prises étiquetées du 07/12 -> (liste de dict par prise, personnes)."""
    repo = Path(repo).resolve()
    sys.path.insert(0, str(repo))
    from csi_preprocess import Config, process_file
    cfg = Config(normalize="none")
    root = repo / SESSION

    takes = []  # dict par prise
    for t in sorted(p.parent for p in root.glob("0[19]_*/**/RX1.csv")):
        try:
            amps = load_take(t, process_file, cfg)
        except Exception as e:  # une prise trop trouée ne doit pas tout arrêter
            print("  écartée :", t.name, e)
            continue
        rel = t.relative_to(root).as_posix()
        segs = [(float(r["debut_s"]), float(r["fin_s"]), r["etiquette"])
                for r in csv.DictReader(open(t / "labels.csv", encoding="utf-8"))]
        starts, Xs = state_windows(amps)
        ys = [LABEL_MAP.get(next((l for d, f, l in segs if d <= (s / FS + WIN_S / 2) < f), None), -1)
              for s in starts]
        e, centres, Xf = fall_windows(amps)
        cls = rel.split("/")[-1].split("_")[0]
        p = C.fall_peak(e) if cls == "FA" else None
        yf = [1 if p is not None and abs(c - p) <= 2 else -1 if p is not None and abs(c - p) <= 12 else 0
              for c in centres]
        takes.append(dict(rel=rel, cls=cls, person=rel.split("/")[1] if "/P" in rel else None, segs=segs,
                          Xs=Xs, ys=np.array(ys), Xf=Xf, yf=np.array(yf), centres=np.array(centres), peak=p))

    persons = sorted({t["person"] for t in takes if t["person"]})
    vides = [t for t in takes if not t["person"]]
    for i, t in enumerate(vides):
        t["person"] = persons[i % len(persons)]
    return takes, persons


def lopo(takes, persons):
    """Prédictions PERSONNE INCONNUE : ajoute à chaque prise "smooth" (état lissé) et "pfall" (P(chute)).
    -> (vrais états, états bruts, états lissés) concaténés."""
    ys_all, raw_all, smo_all = [], [], []
    for p in persons:
        tr = [t for t in takes if t["person"] != p]
        te = [t for t in takes if t["person"] == p]
        ms = rf().fit(*stack(tr, "Xs", "ys"))
        mf = rf(class_weight="balanced_subsample").fit(*stack(tr, "Xf", "yf"))
        for t in te:
            raw = ms.predict(t["Xs"])
            t["smooth"] = smooth(raw)
            ok = t["ys"] >= 0
            ys_all.append(t["ys"][ok]), raw_all.append(raw[ok]), smo_all.append(t["smooth"][ok])
            t["pfall"] = mf.predict_proba(t["Xf"])[:, 1]
    return map(np.concatenate, (ys_all, raw_all, smo_all))


def train(a):
    takes, persons = prepare(a.repo)
    y, raw, smo = lopo(takes, persons)

    n_fa = sum(t["cls"] == "FA" for t in takes)
    lines = [f"Séance 07/12 : {len(takes)} prises ({n_fa} chutes), personnes {', '.join(persons)}",
             f"État : {len(y)} fenêtres de {WIN_S} s ; chute : {sum((t['yf'] == 1).sum() for t in takes)} "
             "fenêtres positives",
             "", "=== 1. État, personne inconnue ==="]
    for name, pr in [("brut", raw), (f"lissé ({SMOOTH} fenêtres)", smo)]:
        cm = confusion_matrix(y, pr, labels=range(len(STATES)))
        lines.append(f"{name:>22} : précision {np.mean(pr == y):.3f} ; rappel "
                     + ", ".join(f"{s} {cm[i, i] / max(cm[i].sum(), 1):.2f}" for i, s in enumerate(STATES)))
    lines.append("Matrice lissée (lignes = vrai, colonnes = prédit) : " + " / ".join(STATES))
    lines += [f"  {s:>9} {row}" for s, row in zip(STATES, confusion_matrix(y, smo, labels=range(len(STATES))))]
    changes = np.mean([np.sum(np.diff(t["smooth"]) != 0) for t in takes])
    lines.append(f"Changements d'état par prise (lissé) : {changes:.1f} en moyenne")

    lines += ["", "=== 2. Alerte chute, personne inconnue ===",
              "Seuil | chutes détectées (par personne) | dont à ±1 s du pic | fausses alarmes / prises sans chute"]
    for thr in THRESHOLDS:
        det, on_time, fp = {p: [0, 0] for p in persons}, 0, []
        for t in takes:
            hit = t["pfall"] >= thr
            if t["cls"] == "FA":
                det[t["person"]][1] += 1
                if hit.any():
                    det[t["person"]][0] += 1
                    on_time += (np.abs(t["centres"][hit] - t["peak"]) <= 4).any()
            elif hit.any():
                fp.append(t["rel"].split("/")[-1])
        tot = sum(d[0] for d in det.values())
        lines.append(f"  {thr:g}{' (retenu)' if thr == SEUIL else ''} | {tot}/{n_fa} ("
                     + ", ".join(f"{p} {d[0]}/{d[1]}" for p, d in det.items())
                     + f") | {on_time} | {len(fp)}/{len(takes) - n_fa} {fp}")

    lines += fall_stats(takes, y, smo)
    report = "\n".join(lines)
    print(report)
    joblib.dump({"etat": rf().fit(*stack(takes, "Xs", "ys")),
                 "chute": rf(class_weight="balanced_subsample").fit(*stack(takes, "Xf", "yf")),
                 "states": STATES, "seuil": SEUIL, "version": "modele_complet_v1"}, a.out)
    with open("results_modele_complet_v1.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n-> {a.out}, results_modele_complet_v1.txt")


# --------------------------------------------------------------------------- prédiction
def predict(a):
    sys.path.insert(0, str(Path(a.repo).resolve()))
    from csi_preprocess import Config, process_file
    cfg = Config(normalize="none")
    ck = joblib.load(a.out)  # pickle : ne charger que des modèles produits par l'équipe
    seuil = a.seuil if a.seuil is not None else ck["seuil"]

    takes = []
    for p in map(Path, a.inputs):
        takes += [p] if (p / "RX1.csv").exists() else sorted({f.parent for f in p.rglob("RX1.csv")})
    if not takes:
        sys.exit("Aucune prise trouvée (dossier avec RX1.csv ... RX4.csv).")

    for t in takes:
        try:
            amps = load_take(t, process_file, cfg)
            starts, Xs = state_windows(amps)
            _, centres, Xf = fall_windows(amps)
            if not starts or not centres:
                raise ValueError("prise trop courte (< 6 s)")
        except Exception as e:  # RX manquant, prise trop trouée ou trop courte...
            print(f"\n{t.name}: ignorée ({e})")
            continue
        pred = smooth(ck["etat"].predict(Xs))
        alerts = merge_alerts([c * C.STEP_S for c in centres], ck["chute"].predict_proba(Xf)[:, 1], seuil)
        print(f"\n{t.name} ({len(amps[0]) / FS:.1f} s){'  <<< ALERTE CHUTE' if alerts else ''}")
        segs = []
        for s, p in zip(starts, pred):
            t0, t1 = s / FS + WIN_S / 2 - STEP_S / 2, s / FS + WIN_S / 2 + STEP_S / 2
            if segs and segs[-1][2] == p:
                segs[-1][1] = t1
            else:
                segs.append([t0, t1, p])
        for d, f, p in segs:
            print(f"  {d:5.1f} - {f:5.1f} s : {ck['states'][p]}")
        for tt, p in alerts:
            print(f"  CHUTE vers {tt:.1f} s (P = {p:.2f}, seuil {seuil})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["train", "predict"])
    ap.add_argument("inputs", nargs="*", help="predict : dossier(s) de prise, ou dossier(s) parents")
    ap.add_argument("--repo", default="../CSI_Prep_PFE")
    ap.add_argument("-o", "--out", default=OUT, help="fichier du modèle")
    ap.add_argument("--seuil", type=float, default=None, help="predict : seuil de P(chute) (défaut 0.3)")
    a = ap.parse_args()
    if a.action == "train":
        train(a)
    else:
        if not a.inputs:
            sys.exit("predict : donner au moins un dossier de prise.")
        predict(a)


if __name__ == "__main__":
    # auto-vérification du lissage et du regroupement des alertes
    assert smooth(np.array([1, 1, 0, 1, 1, 2, 2, 2, 2])).tolist() == [1, 1, 1, 1, 1, 2, 2, 2, 2]
    assert merge_alerts([9.0, 9.5, 10.0, 15.0], [0.5, 0.9, 0.6, 0.45], 0.4) == [(9.5, 0.9), (15.0, 0.45)]
    main()
