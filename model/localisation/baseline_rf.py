"""
Localisation : modèle de référence (classification des repères A1…D4).

Données : acquisition/data/CLASSE_<date>/02_localisation/<sujet>/<prise>/
  - RX1.csv … RX4.csv : timestamp_ms + 64 paires (imaginaire, réel), sans en-tête
  - labels.csv        : debut_ms, fin_ms, …, etiquette (debout|marche|…), detail (repère)

Démarche :
  1. On ne garde que les segments « debout » (sujet immobile sur un repère).
     On retire les 2 premières secondes (annonce vocale + fin du déplacement).
  2. Chaque segment est découpé en fenêtres de 2 s.
  3. Amplitude des 47 sous-porteuses utiles (2-26, 42-63), avec une
     normalisation au choix (--norm) :
       none  : amplitude brute
       trame : chaque trame est divisée par sa moyenne sur les sous-porteuses.
               Enlève le gain automatique (AGC) de l'ESP32, qui change le niveau
               de toutes les sous-porteuses à la fois sans rapport avec la position.
       db    : 20*log10(amplitude), puis on retire la moyenne de la trame.
               Même idée que « trame », mais en échelle logarithmique.
  4. Par fenêtre et par RX : moyenne et écart-type de chaque sous-porteuse
     -> 4 RX x 47 sc x 2 = 376 features.
  5. Option --centrage prise : on retire à chaque feature sa moyenne sur la
     prise (sans utiliser les étiquettes). Corrige la dérive lente d'une prise
     à l'autre. Attention : suppose que la prise visite toutes les positions de
     façon équilibrée ; en usage réel il faudrait une moyenne glissante.
  6. Validation croisée par groupes, jamais par fenêtres tirées au hasard
     (des fenêtres du même arrêt de 15 s seraient en train ET en test) :
       - plusieurs prises : on teste sur une prise, on entraîne sur les autres ;
       - une seule prise  : on teste sur un cycle de visites (ex. un aller-retour
         A1 -> D4), on entraîne sur les autres cycles.

Lancement (depuis la racine du dépôt) :
    python model/localisation/baseline_rf.py
    python model/localisation/baseline_rf.py --seance 2026-12-07 --norm trame
    python model/localisation/baseline_rf.py --comparer      # toutes les variantes
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RACINE = Path(__file__).resolve().parents[2]
DONNEES = RACINE / "acquisition/data"
RX = ["RX1", "RX2", "RX3", "RX4"]
SC_UTILES = list(range(2, 27)) + list(range(42, 64))   # comme DEFAULT_KEEP_SC
REPERES = [f"{l}{c}" for l in "ABCD" for c in "1234"]
POS = {r: ("ABCD".index(r[0]), int(r[1]) - 1) for r in REPERES}


# ---------------------------------------------------------------- où sont les prises

def prises_campagne(campagne: Path, motif: str = "*/*") -> list[tuple[str, Path]]:
    """Prises d'une campagne dont le chemin d'enregistrement correspond au motif, triées.

    Renvoie des couples (chemin d'enregistrement, dossier réel), le premier relatif à la
    campagne, par ex. ("01_vide/vide_011", .../2026-12-07/S_milieu/vide_015).

    Deux rangements coexistent :
      - le jour même, enregistrer_classe.py écrit CLASSE_<date>_<montage>/01_vide/vide_NNN,
        02_localisation/P1/ordreN_NNN, etc. : on cherche d'abord là, sur le disque ;
      - depuis le 09/12, les données du dépôt sont rangées par date (data/README.md) et
        index.csv garde l'ancien chemin de chaque prise : on y cherche ensuite.
    Ainsi les scripts gardent les noms d'enregistrement dans les deux cas.
    """
    trouvees = [(p.relative_to(campagne).as_posix(), p) for p in campagne.glob(motif)
                if p.is_dir() and (p / "RX1.csv").exists()]
    index = DONNEES / "index.csv"
    if not trouvees and index.exists():
        import fnmatch
        idx = pd.read_csv(index, dtype=str).fillna("")
        prefixe = campagne.name + "/"
        for ancien, chemin in zip(idx.ancien_chemin, idx.chemin):
            if ancien.startswith(prefixe) and fnmatch.fnmatchcase(ancien[len(prefixe):], motif):
                trouvees.append((ancien[len(prefixe):], DONNEES / chemin))
    return sorted(trouvees)


def prise(campagne: Path, motif: str) -> Path:
    """Dossier réel de la première prise qui correspond (voir prises_campagne)."""
    p = prises_campagne(campagne, motif)
    if not p:
        raise FileNotFoundError(f"aucune prise {motif} dans {campagne.name} (ni sur le disque ni dans index.csv)")
    return p[0][1]


def campagnes() -> list[str]:
    """Noms des campagnes connues (CLASSE_...) : sur le disque ou dans l'ancien_chemin de index.csv."""
    noms = {p.name for p in DONNEES.glob("CLASSE_*") if p.is_dir()}
    if (DONNEES / "index.csv").exists():
        idx = pd.read_csv(DONNEES / "index.csv", dtype=str).fillna("")
        noms |= {a.split("/")[0] for a in idx.ancien_chemin if a.startswith("CLASSE_")}
    return sorted(noms)


# ---------------------------------------------------------------- lecture

def lire_amplitude(chemin: Path):
    """Renvoie (t_ms, amplitude[n_trames, n_sc]) en ignorant les lignes mal formées."""
    brut = pd.read_csv(chemin, header=None, on_bad_lines="skip").to_numpy(dtype=float)
    if brut.shape[1] != 129:
        raise ValueError(f"{chemin} : {brut.shape[1]} colonnes au lieu de 129")
    brut = brut[~np.isnan(brut).any(axis=1)]          # lignes tronquées
    t = brut[:, 0]
    v = brut[:, 1:]
    imag, reel = v[:, 0::2], v[:, 1::2]
    amp = np.sqrt(imag**2 + reel**2)[:, SC_UTILES]
    garde = amp.mean(axis=1) > 0                      # trames entièrement nulles
    return t[garde], amp[garde]


def normaliser(amp: np.ndarray, norm: str) -> np.ndarray:
    if norm == "trame":
        return amp / amp.mean(axis=1, keepdims=True)
    if norm == "db":
        a = 20 * np.log10(amp + 1.0)                  # +1 : sous-porteuses à 0
        return a - a.mean(axis=1, keepdims=True)
    return amp


_cache = {}


def signaux_prise(dossier_prise: Path):
    """Amplitudes brutes des 4 RX, lues une seule fois par prise."""
    if dossier_prise not in _cache:
        _cache[dossier_prise] = {rx: lire_amplitude(dossier_prise / f"{rx}.csv") for rx in RX}
    return _cache[dossier_prise]


def fenetres_prise(dossier_prise: Path, fenetre_s=2.0, marge_s=2.0, norm="none"):
    """Features de toutes les fenêtres « debout » d'une prise.

    Renvoie X, y (repère) et seg (numéro de l'arrêt dans la prise, 0, 1, 2…).
    """
    labels = pd.read_csv(dossier_prise / "labels.csv")
    labels = labels[labels["etiquette"] == "debout"].reset_index(drop=True)
    signaux = {rx: (t, normaliser(a, norm)) for rx, (t, a) in signaux_prise(dossier_prise).items()}

    X, y, seg = [], [], []
    for i, s in labels.iterrows():
        debut = s["debut_ms"] + marge_s * 1000
        n = int((s["fin_ms"] - debut) // (fenetre_s * 1000))
        for k in range(n):
            a = debut + k * fenetre_s * 1000
            b = a + fenetre_s * 1000
            feats = []
            for rx in RX:
                t, amp = signaux[rx]
                m = (t >= a) & (t < b)
                if m.sum() < 10:          # trop de pertes : fenêtre inutilisable
                    feats = None
                    break
                feats.append(amp[m].mean(axis=0))
                feats.append(amp[m].std(axis=0))
            if feats is not None:
                X.append(np.concatenate(feats))
                y.append(s["detail"])
                seg.append(i)
    return np.array(X), np.array(y), np.array(seg)


def charger(seance: str, sujet: str, fenetre_s: float, marge_s: float, norm: str, centrage: str,
            prises_choisies=None):
    """Toutes les fenêtres d'une séance, avec leur groupe de validation croisée.

    prises_choisies : noms de prises à garder (None = toutes). Utile quand le
    montage a changé en cours de séance : on n'évalue pas ensemble deux montages.
    """
    prises = [(Path(a).name, p) for a, p in prises_campagne(DONNEES / f"CLASSE_{seance}", f"02_localisation/{sujet}/*")
              if (p / "labels.csv").exists() and (not prises_choisies or Path(a).name in prises_choisies)]
    X, y, groupe, visite = [], [], [], []
    for nom, p in prises:
        Xp, yp, sp = fenetres_prise(p, fenetre_s, marge_s, norm)
        if centrage == "prise":
            Xp = Xp - Xp.mean(axis=0)
        if len(prises) > 1:
            gp = np.full(len(yp), nom, dtype=object)
        else:
            # Une seule prise : un groupe = un cycle qui visite chaque repère une fois
            n_rep = len(np.unique(yp))
            gp = np.array([f"cycle {s // n_rep + 1}" for s in sp], dtype=object)
        X.append(Xp)
        y.append(yp)
        groupe.append(gp)
        visite.append(np.array([f"{nom}#{s}" for s in sp], dtype=object))
    return np.vstack(X), np.concatenate(y), np.concatenate(groupe), np.concatenate(visite)


# ---------------------------------------------------------------- évaluation

def construire_modele(nom: str):
    if nom == "rf":
        return RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))


def colonnes_rx(rx_utilises):
    """Indices des features des RX demandés (ordre : RX1 moy, RX1 std, RX2 moy…)."""
    nsc = len(SC_UTILES)
    return np.concatenate([np.arange(2 * nsc * RX.index(r), 2 * nsc * (RX.index(r) + 1))
                           for r in rx_utilises])


def evaluer(X, y, groupe, visite, modele="rf", rx_utilises=RX, detail=False):
    X = X[:, colonnes_rx(rx_utilises)]
    preds = np.empty(len(y), dtype=object)
    for g in np.unique(groupe):
        test = groupe == g
        m = construire_modele(modele).fit(X[~test], y[~test])
        preds[test] = m.predict(X[test])
        if detail:
            print(f"  test = {g:16s} acc fenêtre = {accuracy_score(y[test], preds[test]):.1%}")

    # Vote majoritaire par visite : une décision par arrêt sur un repère
    vote_ok = [pd.Series(preds[visite == v]).mode()[0] == y[visite == v][0] for v in np.unique(visite)]
    d = [np.hypot(POS[v][0] - POS[p][0], POS[v][1] - POS[p][1]) for v, p in zip(y, preds)]
    return {
        "acc": accuracy_score(y, preds),
        "f1": f1_score(y, preds, average="macro"),
        "acc_visite": float(np.mean(vote_ok)),
        "erreur_cases": float(np.mean(d)),
        "n": len(y),
        "preds": preds,
    }


def comparer(sujet, fenetre_s, marge_s):
    """Tableau : chaque séance x normalisation x centrage x modèle."""
    seances = [c.removeprefix("CLASSE_") for c in campagnes()
               if prises_campagne(DONNEES / c, f"02_localisation/{sujet}/*")]
    lignes = []
    for seance in seances:
        for norm in ["none", "trame", "db"]:
            for centrage in ["none", "prise"]:
                X, y, g, v = charger(seance, sujet, fenetre_s, marge_s, norm, centrage)
                if centrage == "prise" and len(np.unique([s.split("#")[0] for s in v])) == 1:
                    continue  # une seule prise : le centrage ne change rien
                for modele in ["logreg", "rf"]:
                    r = evaluer(X, y, g, v, modele)
                    lignes.append({"séance": seance, "norm": norm, "centrage": centrage,
                                   "modèle": modele, "classes": len(np.unique(y)),
                                   "fenêtres": r["n"], "acc": f"{r['acc']:.1%}",
                                   "acc visite": f"{r['acc_visite']:.1%}",
                                   "F1": f"{r['f1']:.3f}", "erreur (cases)": f"{r['erreur_cases']:.2f}"})
                    print(" | ".join(str(x) for x in lignes[-1].values()), flush=True)
    print()
    print(pd.DataFrame(lignes).to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # console Windows (cp1252)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seance", default="2026-12-01", help="date de la campagne (dossier CLASSE_<date>)")
    ap.add_argument("--sujet", default="P1")
    ap.add_argument("--fenetre", type=float, default=2.0, help="durée d'une fenêtre (s)")
    ap.add_argument("--marge", type=float, default=2.0, help="secondes retirées au début de chaque arrêt")
    ap.add_argument("--norm", choices=["none", "trame", "db"], default="none")
    ap.add_argument("--centrage", choices=["none", "prise"], default="none")
    ap.add_argument("--modele", choices=["rf", "logreg"], default="rf")
    ap.add_argument("--rx", nargs="+", default=RX, choices=RX, help="récepteurs utilisés")
    ap.add_argument("--prise", nargs="+", help="prises à utiliser (défaut : toutes celles de la séance)")
    ap.add_argument("--comparer", action="store_true", help="évalue toutes les variantes")
    a = ap.parse_args()

    if a.comparer:
        comparer(a.sujet, a.fenetre, a.marge)
        return

    X, y, g, v = charger(a.seance, a.sujet, a.fenetre, a.marge, a.norm, a.centrage, a.prise)
    classes = sorted(np.unique(y))
    print(f"Séance {a.seance} | {len(y)} fenêtres | {len(classes)} repères | "
          f"modèle {a.modele} | norm {a.norm} | centrage {a.centrage} | RX {' '.join(a.rx)}")
    r = evaluer(X, y, g, v, a.modele, a.rx, detail=True)
    print(f"\nacc fenêtre = {r['acc']:.1%} (hasard {1 / len(classes):.1%})  "
          f"acc visite (vote) = {r['acc_visite']:.1%}  F1 macro = {r['f1']:.3f}")
    cases = np.array([POS[c] for c in classes])
    hasard = np.mean([np.hypot(*(u - w)) for u in cases for w in cases])
    print(f"Erreur moyenne sur la grille : {r['erreur_cases']:.2f} case(s), hasard = {hasard:.2f}")

    print("\nMatrice de confusion (lignes = vrai, colonnes = prédit) :")
    cm = confusion_matrix(y, r["preds"], labels=classes)
    print(pd.DataFrame(cm, index=classes, columns=classes).to_string())


if __name__ == "__main__":
    main()
