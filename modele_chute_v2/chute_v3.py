"""
Caractéristiques de chute v3, partagées par modele_v2.py (entraînement) et temps_reel.py (direct).

En plus du profil d'énergie de train_chute.features (6 s, 24 tranches x RX), pour la fenêtre centrée sur c :
  - VITESSE pendant le pic (±1 s) : part des fréquences rapides (≥ 4 Hz, 1,5-4 Hz), rugosité du signal ;
  - POSITION : niveau moyen de l'amplitude NON filtrée 1,5-3 s après / avant (une personne au sol ne
    renvoie pas les ondes comme debout), et calme après / avant ;
  - RX : écart entre RX du moment et de la force du pic ;
  - FORME : pente de montée et de descente, durée du pic.
Testé le 09/12 (une prise de côté) : sur la collecte 2, AUC 0,46 -> 0,62 (forêt) -> 0,81 (gradient boosting).
"""
import numpy as np

import train_chute as C

FS = 50
K = int(C.STEP_S * FS)  # 12 échantillons par tranche d'énergie


def nouvelles(f, cl, e, c):
    """f, cl : amplitudes filtrées / non filtrées par RX [T, 47] ; e = C.energy(f) ; c = tranche centrale."""
    s, n = c * K, len(f[0])
    sl = lambda a, b: slice(max(0, a), min(n, b))
    out = []
    for x in f:  # vitesse
        seg = x[sl(s - 50, s + 50)]
        seg = seg - seg.mean(0)
        P = np.abs(np.fft.rfft(seg, axis=0)) ** 2
        fr = np.fft.rfftfreq(len(seg), 1 / FS)
        tot = P[fr >= 0.3].sum(0) + 1e-9
        out += [np.log(P[fr >= 4].sum(0) / tot + 1e-6).mean(), np.log(P[(fr >= 1.5) & (fr < 4)].sum(0) / tot + 1e-6).mean(),
                (np.diff(seg, axis=0).std(0) / (seg.std(0) + 1e-9)).mean()]
    for x in cl:  # position
        bef, aft = x[sl(s - 150, s - 75)], x[sl(s + 75, s + 150)]
        r = np.log((aft.mean(0) + 1e-3) / (bef.mean(0) + 1e-3))
        out += [np.abs(r).mean(), np.abs(r).max(), r.std(),
                np.log(aft.std(0).mean() + 1e-6) - np.log(bef.std(0).mean() + 1e-6)]
    seg = e[max(0, c - 4):c + 5]  # RX
    pk = seg.max(0)
    out += [seg.argmax(0).std(), pk.std(), pk.max() - pk.min()]
    m = e[c - C.W // 2:c + C.W // 2].mean(1)  # forme
    dm = np.diff(m)
    out += [dm.max(), dm.min(), (m > (m.max() + m.min()) / 2).sum(), np.argmax(m) - np.argmax(dm)]
    return np.array(out, float)


def features(f, cl, e, c):
    """Vecteur complet du détecteur v3 (ancien profil d'énergie + nouvelles caractéristiques)."""
    return np.nan_to_num(np.r_[C.features(e, c), nouvelles(f, cl, e, c)])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    f = [rng.normal(size=(600, 47)) for _ in range(4)]
    cl = [np.abs(x) + 5 for x in f]
    e = C.energy(f)
    v = features(f, cl, e, len(e) // 2)
    assert v.shape == (4 * C.W + 5 + 35,) and np.isfinite(v).all(), v.shape
    print("auto-test OK", v.shape)
