"""
Détecteur de chute dédié — version 1 (séance du 07/12, émetteur S au milieu).

Pourquoi un modèle à part : dans le modèle d'état (train_posture_v2.py), la chute est noyée parmi des
milliers de fenêtres et le modèle ne voit pas la FORME du mouvement. Ici, oui ou non « chute », et des
caractéristiques qui décrivent cette forme dans le temps.

Signal : énergie du mouvement (log écart-type de l'amplitude filtrée 0.3-10 Hz, moyenne sur les
sous-porteuses) par tranche de 0,25 s et par RX. Fenêtre de 6 s centrée sur un instant :
    * profil d'énergie 24 tranches x 4 RX (montée brutale, pic court, retombée)
    * pic, pic - avant, pic - après, après - avant, durée du pic

Étiquettes : dans chaque prise FA, la chute est recalée sur le VRAI pic de mouvement entre 7 et 14 s
(certaines personnes réagissent en retard au top vocal de 8 s). Positives = fenêtres centrées à ±0,5 s
du pic ; fenêtres entre 0,5 et 3 s du pic écartées (ambiguës) ; tout le reste = « pas chute »,
y compris s'asseoir, se lever, s'allonger, marcher, pièce vide.

Évaluation : PERSONNE INCONNUE (chaque personne testée par un modèle entraîné sans elle).
Une prise déclenche l'alarme si une de ses fenêtres dépasse le seuil de P(chute).

Usage :
    python train_chute.py --repo ../CSI_Prep_PFE
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from train_posture_v2 import SESSION, load_take

FS, STEP_S, WIN_S = 50, 0.25, 6
W = int(WIN_S / STEP_S)          # 24 tranches
THRESHOLDS = [0.3, 0.4, 0.5, 0.6]
SEUIL = 0.4                      # compromis retenu (cf. results_chute_v1.txt)


def energy(amps):
    """[n_tranches, n_rx] : énergie du mouvement par tranche de 0,25 s."""
    k = int(STEP_S * FS)
    m = len(amps[0]) // k
    return np.array([[np.log(x[i * k:(i + 1) * k].std(0) + 1e-6).mean() for x in amps] for i in range(m)])


def features(e, c):
    """Fenêtre de 6 s centrée sur la tranche c."""
    seg = e[c - W // 2:c + W // 2]
    m = seg.mean(1)
    before, after = m[:W // 2 - 4].mean(), m[W // 2 + 4:].mean()
    return np.r_[seg.ravel(), m.max(), m.max() - before, m.max() - after, after - before,
                 (m > m.max() - 0.5).sum()]


def fall_peak(e):
    a, b = int(7 / STEP_S), int(14 / STEP_S)
    return a + int(np.argmax(e.mean(1)[a:b]))


def model():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample",
                                  random_state=0, n_jobs=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="../CSI_Prep_PFE")
    ap.add_argument("-o", "--out", default="chute_model_v1.joblib")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo))
    from csi_preprocess import Config, process_file
    cfg = Config(normalize="none")
    root = repo / SESSION

    info, E = [], []
    for t in sorted(p.parent for p in root.glob("0[19]_*/**/RX1.csv")):
        try:
            E.append(energy(load_take(t, process_file, cfg)))
            info.append(t.relative_to(root).as_posix())
        except Exception as e:  # une prise trop trouée ne doit pas tout arrêter
            print("  écartée :", t.name, e)
    cls = np.array([r.split("/")[-1].split("_")[0] for r in info])
    person = np.array([r.split("/")[1] if "/P" in r else None for r in info], dtype=object)
    persons = sorted(set(person[person != None]))  # noqa: E711
    vides = np.where(person == None)[0]  # noqa: E711
    person[vides] = [persons[i % len(persons)] for i in range(len(vides))]

    X, y, take_id, centre = [], [], [], []
    for k, e in enumerate(E):
        p = fall_peak(e) if cls[k] == "FA" else None
        for c in range(W // 2, len(e) - W // 2 + 1, 2):  # une fenêtre toutes les 0,5 s
            if p is not None and abs(c - p) <= 2:
                lab = 1
            elif p is not None and abs(c - p) <= 12:
                continue
            else:
                lab = 0
            X.append(features(e, c))
            y.append(lab)
            take_id.append(k)
            centre.append(c)
    X, y, take_id, centre = np.array(X), np.array(y), np.array(take_id), np.array(centre)

    proba = np.zeros(len(y))
    for test_p in persons:
        tr, te = person[take_id] != test_p, person[take_id] == test_p
        proba[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]

    fa = cls == "FA"
    lines = [f"Séance 07/12 : {len(info)} prises ({fa.sum()} chutes, {len(persons)} personnes), "
             f"{len(X)} fenêtres de {WIN_S} s dont {y.sum()} « chute »",
             f"Évaluation personne inconnue ({', '.join(persons)} testées chacune par un modèle entraîné sans elle)",
             "", "Seuil P(chute) | chutes détectées (par personne) | fausses alarmes sur prises sans chute"]
    for thr in THRESHOLDS:
        alarm = np.array([(proba[take_id == k] >= thr).any() for k in range(len(info))])
        on_time = sum((np.abs(centre[(take_id == k) & (proba >= thr)] - fall_peak(E[k])) <= 4).any()
                      for k in np.where(fa & alarm)[0])
        byp = ", ".join(f"{p} {alarm[fa & (person == p)].sum()}/{(fa & (person == p)).sum()}" for p in persons)
        fp = [info[k].split("/")[-1] for k in np.where(alarm & ~fa)[0]]
        lines.append(f"  {thr:.1f}{' (retenu)' if thr == SEUIL else ''} | {alarm[fa].sum()}/{fa.sum()} ({byp}) ; "
                     f"dont {on_time} à ±1 s du pic | {len(fp)}/{(~fa).sum()} {fp}")

    report = "\n".join(lines)
    print(report)
    joblib.dump({"model": model().fit(X, y), "seuil": SEUIL, "features": "chute_v1", "fs": FS,
                 "step_s": STEP_S, "win_s": WIN_S}, a.out)
    with open("results_chute_v1.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n-> {a.out}, results_chute_v1.txt")


if __name__ == "__main__":
    main()
