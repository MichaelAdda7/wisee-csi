"""
Localisation EN DIRECT : la personne se déplace, la page montre la case détectée.

Lancement (depuis la racine du dépôt, PC connecté au Wi-Fi WISEE_CSI) :
    python interface/direct.py --campagne CLASSE_2026-12-07_S_milieu
puis ouvrir http://localhost:8502

Sans le matériel, pour essayer (rejoue une prise enregistrée à vitesse réelle) :
    python interface/direct.py --campagne CLASSE_2026-12-07_S_milieu \
        --calib ordre1_001 ordre2_001 --rejeu 02_localisation/P1/ordre3_001

Fonctionnement :
  1. Calibration : le modèle est entraîné sur les prises « ordre » de la campagne
     (arrêts debout sur les 16 repères). Il faut donc enregistrer les ordres le jour
     même, sans rien toucher au montage ensuite (voir deviner.py pour le contrôle).
  2. Réception : comme record_multi.py --udp (même port, même WISEE_HELLO ; paquets
     binaires WSE1 du firmware du 09/12 ou texte de l'ancien firmware). Les deux
     ne peuvent pas tourner en même temps. Option --enregistrer : les trames brutes
     sont aussi écrites au format de record_multi (RXn.txt), réutilisables ensuite.
  3. Toutes les 0,5 s : caractéristiques sur les dernières secondes de chaque RX,
     probabilité de chaque case, lissage dans le temps, indice de mouvement.
  4. Une page web locale (serveur http de Python, sans framework) interroge /etat
     4 fois par seconde et anime la position. Rien ne sort du PC.

Les sous-porteuses sont remises dans l'ordre de export_csv.py (lltf_standard_order)
puis réduites aux 47 utiles, exactement comme les CSV de calibration.
"""
import argparse
import collections
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "model/localisation"))
sys.path.insert(0, str(RACINE / "acquisition/python"))
import baseline_rf as b                                # noqa: E402
from export_csv import lltf_standard_order             # noqa: E402
from wisee_csi.parser import parse_line                # noqa: E402
from wisee_csi.binary import lignes_depuis_datagramme  # noqa: E402

ICI = Path(__file__).resolve().parent
IPS = {f"192.168.4.{200 + k}": f"RX{k}" for k in range(1, 5)}

# Recalibration rapide : 15 s immobile sur chacun des 4 coins (6 s pour s'y rendre).
# On mesure le décalage moyen des caractéristiques entre ces 4 coins et les mêmes coins
# de la calibration, puis on le retire de toutes les mesures suivantes.
# Mesuré le 07/12 (ordres 15 h -> 16 positions 15 h 37, 12 cases hors coins, LDA) :
#   sans correction 4/12 cases, 1,31 m ; avec les 4 coins 7/12, 0,91 m ;
#   centrage sur toute la prise (impossible en direct) 8/12, 0,66 m.
#   Dérive faible (ordres 1-2 -> ordre 3) : 9/12 avec ou sans correction (pas de dégât).
# Ne remplace pas une vraie calibration si le montage a bougé (émetteur, antenne...).
COINS = ["A1", "A4", "D4", "D1"]
COINS_RX = {"RX1": "A1", "RX2": "D1", "RX3": "D4", "RX4": "A4"}   # montage du 07/12, 15 h (option --coins)
COIN_DEPLACEMENT_S, COIN_IMMOBILE_S, COIN_MARGE_S = 6, 15, 3

# Réglage retenu par validation croisée sur les ordres 1-3 du 07/12 à 15 h (on teste
# sur un ordre, on entraîne sur les deux autres ; 48 arrêts, ~300 combinaisons essayées) :
#   LDA (analyse discriminante linéaire, rétrécissement automatique), moyenne seule des
#   47 sous-porteuses par RX, fenêtres de 2 s -> 75 % de cases, 0,63 m d'erreur moyenne
#   sans centrage (RF moyenne + écart-type : 65 %, 0,96 m). L'écart-type ajoutait du bruit,
#   surtout quand un RX perd des trames.
REGLAGE = {"fenetre_s": 2.0, "caracteristiques": "mean", "modele": "lda"}

# Chambre occupée ou vide. On compare le spectre des 2 dernières secondes (dB, par RX) à
# celui de la pièce vide enregistrée avec le même montage : quelqu'un dans la pièce, même
# immobile, le déforme. Le RX le plus touché donne l'« écart au vide ».
# Mesuré sur la séance du 07/12 à 15 h, rejouée (interface/veille.py) : pièce vide reconnue
# 100 % du temps, fausse « chambre vide » 2,6 % du temps. L'ancien modèle appris (forêt
# aléatoire pièce vide / quelqu'un) ne reconnaissait la pièce vide rejouée que 25 % du temps.
# La chambre n'est déclarée vide qu'après ABSENCE_S s sans changement ni mouvement, et
# seulement si la personne a été vue en dernier près de la porte (rangée A) : pour sortir,
# il faut passer par la porte. Sans cette règle : 18 % de fausses « chambre vide ».
ABSENCE_S, PRESENCE_S, RANGEE_PORTE = 10, 1.0, "A"
# La position n'est affichée que si sa probabilité dépasse ce seuil (rejeu du 07/12 :
# affichée 89 % du temps quand la personne est debout, juste 74 % à la case, 81 % à la zone).
SEUIL_CONFIANCE = 0.6


def construire_modele(nom: str):
    if nom == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return b.construire_modele(nom)                      # rf ou logreg


# ---------------------------------------------------------------- caractéristiques

def caracteristiques(signaux: dict, a: float, c: float, quoi: str):
    """signaux : {rx: (t_ms, amplitude[n, 47])}. Une ligne pour l'intervalle [a, c[ (ms)."""
    f = []
    for rx in b.RX:
        t, x = signaux[rx]
        m = (t >= a) & (t < c)
        if m.sum() < 10:
            return None
        seg = np.log(x[m] + 1) if "log" in quoi else x[m]
        f.append(seg.mean(axis=0))
        if "std" in quoi:
            f.append(seg.std(axis=0))
    return np.concatenate(f)


def indice_mouvement(signaux: dict, a: float, c: float):
    """Variabilité relative médiane des sous-porteuses (même calcul que moteur.py)."""
    v = []
    for rx in b.RX:
        t, x = signaux[rx]
        m = (t >= a) & (t < c)
        if m.sum() >= 20:
            v.append(np.median(x[m].std(axis=0) / (x[m].mean(axis=0) + 1e-9)))
    return float(np.mean(v)) if v else None


# ---------------------------------------------------------------- pièce vide

def niveau_db(signaux: dict, a: float, c: float):
    """Niveau moyen (dB) de chaque sous-porteuse, par RX, sur [a, c[ ; None si trop peu de trames."""
    out = []
    for rx in b.RX:
        t, x = signaux[rx]
        m = (t >= a) & (t < c)
        if m.sum() < 10:
            return None
        out.append(20 * np.log10(x[m].mean(axis=0) + 1e-9))
    return np.array(out)                                 # [4, 47]


def ecarts_au_vide(niveau, ref) -> dict:
    """Par RX : baisse moyenne (dB, négative quand on coupe la ligne émetteur -> RX) et
    écart quadratique moyen sur les sous-porteuses (dB, toujours positif)."""
    d = niveau - ref
    return {rx: {"baisse": float(d[k].mean()), "ecart": float(np.sqrt((d[k] ** 2).mean()))}
            for k, rx in enumerate(b.RX)}


def reference_vide(dossiers: list) -> dict | None:
    """Spectre de la pièce vide et seuil d'« écart au vide ». Seuil : chaque enregistrement
    est comparé à la moyenne des autres, 99e centile de ces écarts + 0,5 dB de marge
    (un seul enregistrement : comparé à lui-même, + 1 dB)."""
    niveaux = {}
    for p in dossiers:
        sig = b.signaux_prise(p)
        t0, t1 = _bornes(p, sig)
        v = [niveau_db(sig, a, a + 2000) for a in np.arange(t0 + 3000, t1 - 2000 + 1, 500)]
        if any(x is not None for x in v):
            niveaux[p.name] = [x for x in v if x is not None]
    if not niveaux:
        return None
    ref = np.mean([x for v in niveaux.values() for x in v], axis=0)
    ecarts = []
    for n, v in niveaux.items():
        autres = [x for m, w in niveaux.items() if m != n for x in w] or v
        r = np.mean(autres, axis=0)
        ecarts += [max(e["ecart"] for e in ecarts_au_vide(x, r).values()) for x in v]
    marge = 0.5 if len(niveaux) > 1 else 1.0
    return {"ref": ref, "seuil": float(np.percentile(ecarts, 99) + marge), "sur": list(niveaux)}


# ---------------------------------------------------------------- calibration

def _bornes(dossier: Path, sig):
    return max(t[0] for t, _ in sig.values()), min(t[-1] for t, _ in sig.values())


def _rssi(dossier: Path) -> dict:
    try:
        r = json.load(open(dossier / "summary.json", encoding="utf-8"))["receivers"]
        return {rx: r[rx]["rssi_mean_dbm"] for rx in b.RX            # prise ratée : RSSI absent
                if isinstance(r.get(rx, {}).get("rssi_mean_dbm"), (int, float))}
    except (OSError, KeyError, ValueError):
        return {}


def entrainer(campagne: Path, prises: list[str], reglage: dict, exclure_vides=()) -> dict:
    """Trois choses apprises sur la calibration du jour :
      - le modèle des 16 cases (arrêts debout des ordres) ;
      - le seuil de mouvement : entre l'indice des arrêts debout (90e centile) et
        celui de la marche (25e centile) ;
      - le spectre de la pièce vide (reference_vide), si la campagne a des enregistrements
        de pièce vide faits avec le MÊME montage (RSSI à moins de 3 dB de la calibration) ;
        on préfère ceux de 01_vide (protocole : juste avant les ordres).
        L'indice de mouvement seul ne sait pas faire : une personne immobile a le même
        indice qu'une pièce vide.
    exclure_vides : noms d'enregistrements de pièce vide à ne pas utiliser (rejeu de
    l'interface : la pièce vide rejouée ne doit pas avoir servi à la référence).
    """
    w = reglage["fenetre_s"] * 1000
    X, y, rssi = [], [], collections.defaultdict(list)
    ind_debout, ind_marche = [], []
    for nom in prises:
        dossier = b.prise(campagne, f"02_localisation/*/{nom}")
        sig = b.signaux_prise(dossier)
        lab = pd.read_csv(dossier / "labels.csv")
        for _, s in lab.iterrows():
            debout = s.etiquette == "debout"
            for a in np.arange(s.debut_ms + (2000 if debout else 500), s.fin_ms - 2000 + 1, 500):
                i = indice_mouvement(sig, a, a + 2000)
                if i is not None:
                    (ind_debout if debout else ind_marche).append(i)
            if debout:
                for a in np.arange(s.debut_ms + 2000, s.fin_ms - w + 1, 500):   # fenêtres qui se chevauchent
                    f = caracteristiques(sig, a, a + w, reglage["caracteristiques"])
                    if f is not None:
                        X.append(f)
                        y.append(s.detail)
        for rx, v in _rssi(dossier).items():
            rssi[rx].append(v)
    rssi = {rx: float(np.mean(v)) for rx, v in rssi.items()}
    modele = construire_modele(reglage["modele"]).fit(np.array(X), np.array(y))
    seuil = float((np.percentile(ind_debout, 90) + np.percentile(ind_marche, 25)) / 2) if ind_marche else 0.14

    vides = []      # (chemin d'enregistrement, dossier réel) : voir b.prises_campagne
    for nom, dossier in b.prises_campagne(campagne, "01_vide/*") + b.prises_campagne(campagne, "09_prises/vide/*"):
        r = _rssi(dossier)
        if Path(nom).name in exclure_vides:
            continue
        if r and all(abs(r[rx] - rssi[rx]) <= 3 for rx in rssi if rx in r):
            vides.append((nom, dossier))
    protocole = [p for nom, p in vides if nom.startswith("01_vide/")]
    ref_vide = reference_vide(protocole or [p for _, p in vides])
    X, y = np.array(X), np.array(y)
    coins = {c: X[y == c].mean(axis=0) for c in COINS if (y == c).any()}
    return {"modele": modele, "rssi": rssi, "n": len(X), "seuil_mouvement": seuil,
            "ref_vide": ref_vide, "vides": [Path(nom).name for nom, _ in vides], "coins": coins}


# ---------------------------------------------------------------- état partagé

class Direct:
    """Tampons des 4 RX + calcul périodique de la position."""

    def __init__(self, calib: dict, reglage, infos):
        self.modele, self.rssi_calib = calib["modele"], calib["rssi"]
        self.ref_vide, self.seuil = calib["ref_vide"], calib["seuil_mouvement"]
        # présence : occupée ou non, secondes calmes / agitées d'affilée, dernière case vue
        self.present, self.calme, self.agite, self.derniere_case, self.dernier_t = False, 0.0, 0.0, None, None
        self.reglage, self.infos = reglage, infos
        self.coins_calib = calib["coins"]
        self.recal = None                     # recalibration rapide en cours
        self.decalage = None                  # correction issue des 4 coins
        self.correction = None                # texte affiché
        self.classes = list(self.modele.classes_)
        self.xy = np.array([b.POS[c] for c in self.classes], float)       # (ligne, colonne)
        self.tampons = {rx: collections.deque() for rx in b.RX}
        self.rssi = {rx: collections.deque(maxlen=300) for rx in b.RX}
        self.verrou = threading.Lock()
        self.lisse = None
        self.labels = None                    # rejeu : vraies positions (labels.csv)
        self.horloge = lambda: time.time() * 1000
        self.etat = {"pret": False}

    def ajouter(self, rx, t_ms, amp, rssi=None):
        with self.verrou:
            self.tampons[rx].append((t_ms, amp))
            if rssi is not None:
                self.rssi[rx].append(rssi)

    def lancer_recalibration(self):
        if len(self.coins_calib) < 4:
            self.correction = "impossible : la calibration ne contient pas les 4 coins"
            return
        self.recal = {"debut": None, "mesures": {c: [] for c in COINS}}    # démarre au prochain calcul

    def retirer_correction(self):
        self.recal, self.decalage, self.correction = None, None, None

    def _suivre_recalibration(self, maintenant_ms, f):
        """Guide la personne de coin en coin et collecte les fenêtres immobiles."""
        duree = (COIN_DEPLACEMENT_S + COIN_IMMOBILE_S) * 1000
        # démarrage, ou horloge qui recule (rejeu : passage de l'heure du PC à celle de la prise)
        if self.recal["debut"] is None or maintenant_ms < self.recal["debut"]:
            self.recal["debut"] = maintenant_ms
        ecoule = maintenant_ms - self.recal["debut"]
        k = int(ecoule // duree)
        if k >= len(COINS):
            ecarts = [np.mean(v, axis=0) - self.coins_calib[c] for c, v in self.recal["mesures"].items() if len(v) >= 3]
            if len(ecarts) == len(COINS):
                self.decalage = np.mean(ecarts, axis=0)
                self.correction = "active (4 coins, " + time.strftime("%H:%M", time.localtime(maintenant_ms / 1000)) + ")"
            else:
                self.correction = "échouée : pas assez de mesures sur un coin, recommencer"
            self.recal = None
            return None
        dans = ecoule - k * duree
        immobile = dans >= COIN_DEPLACEMENT_S * 1000
        # fenêtre de 2 s entièrement dans la phase immobile, après la marge
        if f is not None and dans - self.reglage["fenetre_s"] * 1000 >= (COIN_DEPLACEMENT_S + COIN_MARGE_S) * 1000:
            self.recal["mesures"][COINS[k]].append(f)
        reste = (duree - dans) / 1000 if immobile else (COIN_DEPLACEMENT_S * 1000 - dans) / 1000
        return {"coin": COINS[k], "etape": k + 1, "total": len(COINS),
                "phase": "immobile" if immobile else "déplacement", "reste_s": round(reste)}

    def calculer(self, maintenant_ms):
        w = self.reglage["fenetre_s"] * 1000
        with self.verrou:
            for d in self.tampons.values():                   # on garde 10 s
                while d and d[0][0] < maintenant_ms - 10000:
                    d.popleft()
            signaux = {rx: (np.array([t for t, _ in d]), np.array([a for _, a in d]))
                       if d else (np.zeros(0), np.zeros((0, len(b.SC_UTILES))))
                       for rx, d in self.tampons.items()}
            rssi = {rx: (float(np.mean(v)) if v else None) for rx, v in self.rssi.items()}
        fps = {rx: int(((t >= maintenant_ms - 2000) & (t < maintenant_ms)).sum() / 2) for rx, (t, _) in signaux.items()}
        indice = indice_mouvement(signaux, maintenant_ms - 2000, maintenant_ms)
        f = caracteristiques(signaux, maintenant_ms - w, maintenant_ms, self.reglage["caracteristiques"])
        niveau = niveau_db(signaux, maintenant_ms - 2000, maintenant_ms)
        recal = self._suivre_recalibration(maintenant_ms, f) if self.recal else None
        if f is not None and self.decalage is not None:
            f = f - self.decalage

        verite = None
        if self.labels is not None:
            l = self.labels[(self.labels.debut_ms <= maintenant_ms) & (self.labels.fin_ms > maintenant_ms)]
            if not l.empty:
                verite = {"etiquette": l.etiquette.iloc[0], "detail": str(l.detail.iloc[0])}
        etat = {"pret": True, "t": maintenant_ms, "fps": fps, "indice": indice, "verite": verite,
                "seuil_mouvement": self.seuil, "recal": recal, "correction": self.correction,
                "rssi": {rx: {"direct": rssi[rx], "calib": self.rssi_calib.get(rx)} for rx in b.RX},
                "infos": self.infos}

        # chambre occupée ou vide (voir ABSENCE_S) ; écart au vide de chaque RX
        lignes = ecarts_au_vide(niveau, self.ref_vide["ref"]) if niveau is not None and self.ref_vide else None
        changement = max(v["ecart"] for v in lignes.values()) if lignes else None
        dt = 0.0 if self.dernier_t is None else min(2.0, max(0.0, (maintenant_ms - self.dernier_t) / 1000))
        self.dernier_t = maintenant_ms
        mouvement = indice is not None and indice >= self.seuil
        if indice is not None:
            if self.ref_vide is None:
                self.present = True                  # pas de pièce vide enregistrée : on ne sait pas dire « vide »
            else:
                signe = mouvement or (changement is not None and changement > self.ref_vide["seuil"])
                self.calme, self.agite = (0.0, self.agite + dt) if signe else (self.calme + dt, 0.0)
                pres_porte = self.derniere_case is None or self.derniere_case[0] == RANGEE_PORTE
                if self.present and self.calme >= ABSENCE_S and pres_porte:
                    self.present, self.derniere_case = False, None
                elif not self.present and self.agite >= PRESENCE_S:
                    self.present = True
        etat["etat"] = ("signal perdu" if indice is None else "absent" if not self.present
                        else "mouvement" if mouvement else "immobile")
        etat["activite"] = {"signal perdu": "signal insuffisant", "absent": "pièce vide",
                            "mouvement": "en déplacement", "immobile": "immobile"}[etat["etat"]]
        etat["absent"] = etat["etat"] == "absent"
        etat.update(lignes=lignes, changement=changement,
                    seuil_changement=None if self.ref_vide is None else self.ref_vide["seuil"],
                    vide_detectable=self.ref_vide is not None, case_affichee=None)

        if f is not None:
            p = self.modele.predict_proba(f[None])[0]
            # lissage : réagit vite pendant un déplacement, plus calme à l'arrêt
            alpha = 0.6 if etat["activite"] == "en déplacement" else 0.35
            self.lisse = p if self.lisse is None else alpha * p + (1 - alpha) * self.lisse
            q = self.lisse / self.lisse.sum()
            k = int(q.argmax())
            ligne, col = (q[:, None] * self.xy).sum(axis=0)
            etat.update(case=self.classes[k], confiance=float(q[k]),
                        probas={c: float(v) for c, v in zip(self.classes, q)},
                        position={"ligne": float(ligne), "colonne": float(col)})
            if etat["etat"] in ("immobile", "mouvement"):
                self.derniere_case = self.classes[k]
                if q[k] >= SEUIL_CONFIANCE:
                    etat["case_affichee"] = self.classes[k]
        with self.verrou:
            self.etat = etat


# ---------------------------------------------------------------- sources de trames

def recevoir_udp(direct: Direct, port: int, stop: threading.Event, fichiers=None):
    """Comme record_multi.udp_reader : un socket, WISEE_HELLO chaque seconde."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(0.2)
    tampons, dernier_hello = {}, 0.0
    while not stop.is_set():
        if time.time() - dernier_hello >= 1.0:
            for ip in IPS:
                try:
                    sock.sendto(b"WISEE_HELLO", (ip, port))
                except OSError:
                    pass
            dernier_hello = time.time()
        try:
            data, (ip, _) = sock.recvfrom(65535)
        except (socket.timeout, ConnectionResetError):
            continue
        maintenant = time.time()
        rx = IPS.get(ip)
        if rx is None:
            continue
        binaire, lignes = lignes_depuis_datagramme(data)
        if binaire:                     # firmware depuis le 09/12 : paquet WSE1 de 1 à 5 trames
            buf = "".join(l.rstrip("\n") + "\n" for l in lignes)
        else:                           # ancien firmware : texte, une ligne peut arriver en morceaux
            buf = tampons.get(rx, "") + data.decode("ascii", errors="replace")
        while "\n" in buf:
            ligne, buf = buf.split("\n", 1)
            fr = parse_line(ligne, host_ts=maintenant)
            if fr is None or fr.raw.size < 128:
                continue
            v = lltf_standard_order(fr.raw, fr.meta.get("secondary_channel", 0)).astype(float)
            amp = np.sqrt(v[0::2] ** 2 + v[1::2] ** 2)[b.SC_UTILES]
            if amp.mean() > 0:
                rssi = fr.meta.get("rssi")
                direct.ajouter(rx, maintenant * 1000, amp, rssi if isinstance(rssi, int) else None)
            if fichiers:
                fichiers[rx].write("%.6f\t%s\n" % (maintenant, ligne.strip()))
        if not binaire:
            tampons[rx] = buf


def rejouer(direct: Direct, dossier: Path, vitesse: float, stop: threading.Event):
    """Rejoue une prise enregistrée (CSV) en temps réel, avec la vraie position si elle est connue.
    L'horloge du calcul suit celle de la prise : les fenêtres gardent leur durée réelle."""
    sig = b.signaux_prise(dossier)
    if (dossier / "labels.csv").exists():
        direct.labels = pd.read_csv(dossier / "labels.csv")
    t0 = min(t[0] for t, _ in sig.values())
    evenements = sorted((t, rx, k) for rx, (ts, _) in sig.items() for k, t in enumerate(ts))
    debut = time.time()
    direct.horloge = lambda: t0 + (time.time() - debut) * 1000 * vitesse
    for t, rx, k in evenements:
        if stop.is_set():
            return
        attente = (t - t0) / 1000 / vitesse - (time.time() - debut)
        if attente > 0:
            time.sleep(attente)
        direct.ajouter(rx, t, sig[rx][1][k])
    direct.infos["fin_rejeu"] = True


# ---------------------------------------------------------------- serveur web

def serveur(direct: Direct, port: int):
    page = (ICI / "direct.html").read_text(encoding="utf-8")
    # coin de chaque RX sur le plan (option --coins), injecté à la place de celui du 07/12
    coins = json.dumps(direct.infos.get("coins_rx", COINS_RX))
    page = page.replace('const COIN = {RX1: "A1", RX2: "D1", RX3: "D4", RX4: "A4"};', f"const COIN = {coins};")
    page = page.encode("utf-8")

    class Gestion(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/etat"):
                with direct.verrou:
                    corps = json.dumps(direct.etat, ensure_ascii=False).encode("utf-8")
                type_ = "application/json; charset=utf-8"
            else:
                corps, type_ = page, "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", type_)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(corps)

        def do_POST(self):
            if self.path.startswith("/recalibrer"):
                direct.lancer_recalibration()
            elif self.path.startswith("/sans_correction"):
                direct.retirer_correction()
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):          # pas de ligne par requête dans la console
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Gestion)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campagne", required=True, help="dossier de acquisition/data (montage du jour)")
    ap.add_argument("--calib", nargs="*", default=[], help="prises de calibration (défaut : tous les ordreN de la campagne)")
    ap.add_argument("--rejeu", default="", help="chemin d'une prise dans la campagne, au lieu du direct")
    ap.add_argument("--vitesse", type=float, default=1.0, help="rejeu : vitesse")
    ap.add_argument("--udp", type=int, default=5005)
    ap.add_argument("--port", type=int, default=8502, help="port de la page web")
    ap.add_argument("--enregistrer", action="store_true", help="direct : écrit aussi les trames brutes (RXn.txt)")
    ap.add_argument("--sans-navigateur", action="store_true", help="ne pas ouvrir la page automatiquement")
    ap.add_argument("--coins", nargs="+", default=[],
                    help="coin de chaque RX sur le plan si le montage a changé, ex. RX1=D4 RX3=A1")
    ap.add_argument("--fenetre", type=float, default=REGLAGE["fenetre_s"])
    ap.add_argument("--caracteristiques", default=REGLAGE["caracteristiques"])
    ap.add_argument("--modele", default=REGLAGE["modele"])
    args = ap.parse_args()

    campagne = b.DONNEES / args.campagne
    calib = args.calib or [Path(nom).name for nom, p in b.prises_campagne(campagne, "02_localisation/*/ordre*")
                           if (p / "labels.csv").exists()]
    if not calib:
        raise SystemExit(f"Aucune prise « ordre » dans {campagne.name} : enregistrer d'abord la calibration.")
    reglage = {"fenetre_s": args.fenetre, "caracteristiques": args.caracteristiques, "modele": args.modele}
    print(f"Calibration sur {', '.join(calib)} ({reglage}) ...")
    cal = entrainer(campagne, calib, reglage)
    print(f"  {cal['n']} fenêtres, {len(cal['modele'].classes_)} cases ; seuil de mouvement {cal['seuil_mouvement']:.3f}")
    rv = cal["ref_vide"]
    print("  pièce vide : " + (f"référence {', '.join(rv['sur'])}, seuil d'écart {rv['seuil']:.2f} dB" if rv else
                               "AUCUN enregistrement du même montage : « chambre vide » non détectable"))

    infos = {"campagne": args.campagne, "calibration": calib, "reglage": reglage,
             "source": f"rejeu {args.rejeu} ×{args.vitesse:g}" if args.rejeu else f"direct UDP {args.udp}"}
    infos["vides"] = rv["sur"] if rv else []
    infos["coins_rx"] = {**COINS_RX, **dict(c.upper().split("=") for c in args.coins)}
    direct = Direct(cal, reglage, infos)
    stop = threading.Event()

    fichiers = None
    if args.rejeu:
        threading.Thread(target=rejouer, args=(direct, b.prise(campagne, args.rejeu), args.vitesse, stop), daemon=True).start()
    else:
        if args.enregistrer:
            dossier = campagne / "12_direct" / time.strftime("direct_%H%M%S")
            dossier.mkdir(parents=True, exist_ok=True)
            fichiers = {rx: open(dossier / f"{rx}.txt", "w") for rx in b.RX}
            print(f"  trames brutes écrites dans {dossier}")
        threading.Thread(target=recevoir_udp, args=(direct, args.udp, stop, fichiers), daemon=True).start()

    def boucle():
        while not stop.is_set():
            direct.calculer(direct.horloge())
            time.sleep(0.5 / (args.vitesse if args.rejeu else 1))
    threading.Thread(target=boucle, daemon=True).start()

    httpd = serveur(direct, args.port)
    print(f"Page : http://localhost:{args.port}   (Ctrl+C pour arrêter)")
    if not args.sans_navigateur:              # le serveur est prêt : on ouvre la page tout de suite
        import webbrowser
        threading.Timer(0.5, webbrowser.open, args=(f"http://localhost:{args.port}",)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        httpd.server_close()
        for f in (fichiers or {}).values():
            f.close()


if __name__ == "__main__":
    main()
