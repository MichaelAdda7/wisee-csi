"""
Évaluation sur VOTRE dataset (acquisition/data/DATASET, campagne du 10/11/2026, 4 récepteurs).

Une prise de 8 s = un exemple. Pour chaque RX : csi_preprocess.py (préréglage activité, SANS z-score),
puis caractéristiques par sous-porteuse :
    * log(écart-type) de l'amplitude filtrée 0.3-10 Hz  -> énergie du mouvement
    * profil moyen de l'amplitude non filtrée / sa moyenne -> empreinte statique (présence, posture)
4 RX x 2 x 47 = 376 caractéristiques. Classifieur : forêt aléatoire.

Tests :
  A. 1 personne (p1) : chute / assis / debout / marche. Split CHRONOLOGIQUE dans chaque classe
     (70 % premières prises -> train, 30 % dernières -> test), jamais de prises voisines mélangées.
  B. Contrôle de dérive : dans chaque classe p1, prédire "début de bloc" vs "fin de bloc".
     Si c'est facile, le signal dérive avec le temps et le test A peut être gonflé
     (les classes ont été enregistrées par blocs successifs).
  C. Mouvement vs immobile avec plusieurs personnes : train sur p1/p2/p4, test sur p5.

Les prises "inutilisable" de index.csv sont écartées.

Usage :
    python dataset_wisee.py --repo ../CSI_Prep_PFE
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

RX = ["RX1", "RX2", "RX3", "RX4"]
P1_CLASSES = ["chute", "assis", "debout", "marche"]


def take_features(take_dir, process_file, cfg):
    feats = []
    for rx in RX:
        r, _, _ = process_file(take_dir / f"{rx}.csv", cfg)
        prof = r["amp_clean"].mean(0)
        feats += [np.log(r["amp"].std(0) + 1e-6), prof / (prof.mean() + 1e-9)]
    return np.concatenate(feats)


def load(repo):
    sys.path.insert(0, str(repo))
    from csi_preprocess import Config, process_file

    root = repo / "acquisition/data/DATASET"
    rows = [r for r in csv.DictReader(open(root / "index.csv", encoding="utf-8"))
            if r["qualite"] != "inutilisable"]
    rows.sort(key=lambda r: r["date"])
    cfg = Config(normalize="none")
    X, meta, errors = [], [], []
    for r in rows:
        try:
            X.append(take_features(root / r["chemin"], process_file, cfg))
            meta.append(r)
        except Exception as e:  # une prise trop trouée ne doit pas tout arrêter
            errors.append(f"{r['chemin']}: {e}")
    for e in errors:
        print("  écartée :", e)
    return np.array(X), meta


def rf():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, random_state=0, n_jobs=-1)


def show(title, names, y, pred):
    print(f"\n{title} : précision {np.mean(y == pred):.3f}  (hasard ≈ {1 / len(names):.2f})")
    print("  lignes = vrai, colonnes = prédit", names)
    for n, row in zip(names, confusion_matrix(y, pred, labels=range(len(names)))):
        print(f"  {n:>9} {row}")


def chrono_split(idx, frac=0.7):
    """idx déjà triés par date -> (premiers 70 %, derniers 30 %)."""
    k = int(round(len(idx) * frac))
    return idx[:k], idx[k:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="../CSI_Prep_PFE")
    repo = Path(ap.parse_args().repo).resolve()
    X, meta = load(repo)
    act = np.array([m["activite"] for m in meta])
    npers = np.array([int(m["personnes"]) for m in meta])
    print(f"{len(X)} prises utilisables, {X.shape[1]} caractéristiques")

    motion = np.concatenate([np.arange(94 * i, 94 * i + 47) for i in range(len(RX))])
    feature_sets = {"tout": np.arange(X.shape[1]), "mouvement seul": motion,
                    "empreinte statique seule": motion + 47}
    y = np.array([P1_CLASSES.index(a) if a in P1_CLASSES else -1 for a in act])
    tr, te = [], []
    for c in P1_CLASSES:
        a, b = chrono_split(np.where((act == c) & (npers == 1))[0])
        tr += list(a)
        te += list(b)

    for name, cols in feature_sets.items():
        Xs = X[:, cols]
        # A. posture, 1 personne
        pred = rf().fit(Xs[tr], y[tr]).predict(Xs[te])
        show(f"A [{name}] p1, 30 % dernières prises de chaque classe", P1_CLASSES, y[te], pred)

        # B. contrôle de dérive : début vs fin de bloc, dans chaque classe
        drift = []
        for c in P1_CLASSES:
            idx = np.where((act == c) & (npers == 1))[0]
            half = np.arange(len(idx)) >= len(idx) // 2
            acc = []
            for k in range(5):  # 1 prise sur 5 en test
                te_m = np.arange(len(idx)) % 5 == k
                p = rf().fit(Xs[idx[~te_m]], half[~te_m]).predict(Xs[idx[te_m]])
                acc.append(np.mean(p == half[te_m]))
            drift.append(f"{c} {np.mean(acc):.2f}")
        print("  B. dérive (début vs fin d'un même bloc, hasard 0.50) :", ", ".join(drift))

    # C. mouvement vs immobile, plusieurs personnes, test sur p5
    m = np.isin(act, ["marche", "debout", "assis"])
    yb = (act == "marche").astype(int)
    tr_m, te_m = m & (npers != 5), m & (npers == 5)
    pred = rf().fit(X[tr_m], yb[tr_m]).predict(X[te_m])
    show("C. mouvement vs immobile, train p1/p2/p4 -> test p5", ["immobile", "mouvement"], yb[te_m], pred)


if __name__ == "__main__":
    main()
