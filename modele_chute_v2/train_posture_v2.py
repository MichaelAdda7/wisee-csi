"""
Modèle d'état / chute — version 2, sur la séance du 07/12 (émetteur S au milieu).

Données : acquisition/data/CLASSE_2026-12-07_S_milieu
    09_prises/<P1|P2|vide>/<PRISE>/RX1-4.csv + labels.csv  (prises de 20 s, vides de 60 s)
    01_vide/vide_NNN/                                        (pièces vides de 60 s)

Chaque prise est découpée en fenêtres glissantes de WIN_S s (pas STEP_S). 4 états :
    vide       pièce vide
    immobile   debout, assis, au sol / allongé immobile
    mouvement  marche, s'asseoir, se lever, s'allonger
    chute      fenêtre qui recouvre au moins 2 s du segment "chute" de labels.csv
Sinon l'étiquette est celle du segment qui contient le centre de la fenêtre
("debout_ou_assis" du début des LD : ambigu, écarté ; fenêtres de bord de chute < 2 s : écartées).

Pourquoi pas debout / assis séparés : testé (7 états), assis vs debout immobile reste au niveau du
hasard, même pour une personne déjà vue et même en ajoutant le dataset du 10/11 (cf. README).

Caractéristiques : énergie du mouvement, log(écart-type) de l'amplitude filtrée 0.3-10 Hz,
par sous-porteuse et par RX (4 x 47). L'empreinte statique (profil / pièce vide) gagne quelques
points sur cette séance mais perd les chutes et dépend du montage : non utilisée.

Évaluation : PERSONNE INCONNUE. Chaque personne est testée avec un modèle entraîné sans elle.
Les pièces vides sont réparties à tour de rôle entre les personnes (plis).
Alarme par prise : une prise FA doit avoir au moins une fenêtre "chute" ; une autre aucune.

Modèle final : réentraîné sur toutes les prises -> posture_model_v2.joblib

Usage :
    python train_posture_v2.py --repo ../CSI_Prep_PFE
"""
import argparse
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix

from dataset_wisee import RX, rf

SESSION = "acquisition/data/CLASSE_2026-12-07_S_milieu"
WIN_S, STEP_S, FS = 3, 0.5, 50
STATES = ["vide", "immobile", "mouvement", "chute"]
LABEL_MAP = {"vide": 0, "debout": 1, "assis": 1, "au_sol": 1, "allonge": 1,
             "marche": 2, "s_asseoir": 2, "se_lever": 2, "s_allonger": 2}
CHUTE = 3


def load_take(take_dir, process_file, cfg):
    """-> liste des amplitudes filtrées [T, 47] par RX, tronquées à la même longueur."""
    amps = [process_file(take_dir / f"{rx}.csv", cfg)[0]["amp"] for rx in RX]
    n = min(len(x) for x in amps)
    return [x[:n] for x in amps]


def window_features(amps, a, b):
    return np.concatenate([np.log(x[a:b].std(0) + 1e-6) for x in amps])


def window_label(segs, t0, t1):
    for d, f, lab in segs:
        if lab == "chute" and min(t1, f) - max(t0, d) >= 2:
            return CHUTE
    mid = (t0 + t1) / 2
    lab = next((lab for d, f, lab in segs if d <= mid < f), None)
    return LABEL_MAP.get(lab)  # None -> fenêtre écartée (ambiguë ou bord de chute)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="../CSI_Prep_PFE")
    ap.add_argument("-o", "--out", default="posture_model_v2.joblib")
    ap.add_argument("-r", "--results", default="results_posture_v2.txt")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo))
    from csi_preprocess import Config, process_file
    cfg = Config(normalize="none")
    root = repo / SESSION

    index = {r["chemin"]: r for r in csv.DictReader(open(root / "index.csv", encoding="utf-8"))}
    info, sigs = [], {}
    for t in sorted(p.parent for p in root.glob("0[19]_*/**/RX1.csv")):
        rel = t.relative_to(root).as_posix()
        if index.get(rel, {}).get("qualite") == "inutilisable":
            continue
        try:
            sigs[rel] = load_take(t, process_file, cfg)
            info.append(rel)
        except Exception as e:  # une prise trop trouée ne doit pas tout arrêter
            print("  écartée :", rel, e)

    w = WIN_S * FS
    X, y, take_id = [], [], []
    for k, rel in enumerate(info):
        segs = [(float(r["debut_s"]), float(r["fin_s"]), r["etiquette"])
                for r in csv.DictReader(open(root / rel / "labels.csv", encoding="utf-8"))]
        for s in range(0, len(sigs[rel][0]) - w + 1, int(STEP_S * FS)):
            lab = window_label(segs, s / FS, (s + w) / FS)
            if lab is not None:
                X.append(window_features(sigs[rel], s, s + w))
                y.append(lab)
                take_id.append(k)
    X, y, take_id = np.array(X), np.array(y), np.array(take_id)

    person = np.array([rel.split("/")[1] if "/P" in rel else None for rel in info], dtype=object)
    vides = np.where(person == None)[0]  # noqa: E711
    persons = sorted(set(person[person != None]))  # noqa: E711
    person[vides] = [persons[i % len(persons)] for i in range(len(vides))]
    cls = np.array([rel.split("/")[-1].split("_")[0] for rel in info])
    qual = [index.get(rel, {}).get("qualite", "?") for rel in info]

    lines = [f"Séance 07/12 (S au milieu) : {len(info)} prises, {len(X)} fenêtres de {WIN_S} s "
             f"(pas {STEP_S} s), {X.shape[1]} caractéristiques",
             "Prises par type : " + ", ".join(f"{c} {np.sum(cls == c)}" for c in sorted(set(cls))),
             "Prises dégradées (gardées) : "
             + ", ".join(r.split("/")[-1] for r, q in zip(info, qual) if q == "degradee"),
             "Fenêtres par état : " + ", ".join(f"{s} {np.sum(y == i)}" for i, s in enumerate(STATES))]

    # contrôle de synchro : le pic de mouvement des prises à transition doit tomber vers 8-13 s
    for c in ["FA", "SD", "GU", "LD"]:
        curve = np.nanmean([[np.mean([np.log(x[s * FS:(s + 1) * FS].std(0) + 1e-6).mean() for x in sigs[rel]])
                          for s in range(20)] for rel in np.array(info)[cls == c]], axis=0)
        lines.append(f"Contrôle synchro {c} : pic de mouvement à {np.argmax(curve)}-{np.argmax(curve) + 1} s "
                     "(top vocal à 8 s ; prises plus courtes que 20 s ignorées au-delà de leur fin)")

    pid = person[take_id]
    pred = np.empty_like(y)
    for test_p in persons:
        tr, te = pid != test_p, pid == test_p
        pred[te] = rf().fit(X[tr], y[tr]).predict(X[te])
    cm = confusion_matrix(y, pred, labels=range(len(STATES)))
    alarm = np.array([(pred[take_id == k] == CHUTE).any() for k in range(len(info))])
    fa = cls == "FA"
    lines += [f"\n=== Personne inconnue (chaque personne testée par un modèle entraîné sans elle : {", ".join(persons)}) ===",
              f"Précision par fenêtre : {np.mean(pred == y):.3f}  (hasard ≈ {1 / len(STATES):.2f})",
              "Rappel par état : " + ", ".join(f"{s} {cm[i, i] / max(cm[i].sum(), 1):.2f}"
                                               for i, s in enumerate(STATES)),
              "Matrice (lignes = vrai, colonnes = prédit) : " + " / ".join(STATES)]
    lines += [f"  {s:>9} {row}" for s, row in zip(STATES, cm)]
    lines.append(f"Alarme chute par prise : {alarm[fa].sum()}/{fa.sum()} chutes détectées, "
                 f"{alarm[~fa].sum()}/{(~fa).sum()} fausses alarmes ("
                 + (", ".join(r.split("/")[-1] for r, al, f in zip(info, alarm, fa) if al and not f) or "aucune")
                 + ")")

    report = "\n".join(lines)
    print(report)
    model = rf().fit(X, y)
    joblib.dump({"model": model, "states": STATES, "features": "motion_v2", "rx": RX,
                 "win_s": WIN_S, "step_s": STEP_S, "fs": FS}, a.out)
    with open(a.results, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n-> {a.out}, {a.results}")


if __name__ == "__main__":
    main()
