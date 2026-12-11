"""
Détection EN TEMPS RÉEL de la SITUATION : vide / immobile / mouvement + alerte chute,
à partir des trames CSI reçues en UDP depuis les 4 récepteurs (via le point d'accès).

Même réception que record_multi.py / enregistrer_classe.py : tous les RX envoient sur le port UDP 5005,
on les distingue par leur adresse IP, et le PC envoie WISEE_HELLO à chaque RX toutes les secondes pour
qu'il sache où envoyer. Puis, toutes les 0,5 s, sur les 10 dernières secondes de chaque RX :
    trames -> même pré-traitement que csi_preprocess.py (47 sous-porteuses, Hampel, 50 Hz, filtre 0.3-10 Hz)
           -> modele_complet_v2.joblib (défaut ; v1 : --model modele_complet_v1.joblib) : état lissé + P(chute)
           -> suivi_simple.SuiviSimple : vide / immobile (personne présente sans bouger) / mouvement,
              alerte chute (« chute » affiché 10 s). « Au sol » n'est plus affiché : pas mesurable
              (cf. suivi_simple.py ; l'ancien suivi reste dans suivi_posture.py)
Latence : l'état porte sur la fenêtre [-5 s ; -2 s] et la chute sur [-8 s ; -2 s] (le filtre a besoin
d'un peu de signal après l'instant analysé) : une chute est signalée ~5 s après avoir eu lieu.

Conditions : MÊME MONTAGE que l'entraînement (S au milieu, RX aux coins, rien n'a bougé), le
programme d'enregistrement (enregistrer_classe.py / record_multi.py) doit être ARRÊTÉ (un seul programme
peut écouter le port 5005).

Usage :
    python temps_reel.py                                    # RX1-4 = 192.168.4.201-204, port 5005
    python temps_reel.py --map 192.168.4.201=RX1 192.168.4.202=RX2 192.168.4.203=RX3 192.168.4.204=RX4
    python temps_reel.py --seuil 0.2 --bip                  # plus sensible, bip sonore à chaque alerte
    python temps_reel.py --rejouer <dossier_de_prise>       # sans ESP32 : rejoue RX1-4.csv en temps réel
Ctrl+C pour arrêter. Chaque ligne est aussi écrite dans journaux/journal_temps_reel_<date>.csv.
"""
import argparse
import collections
import csv
import os
import queue
import socket
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np

import chute_v3 as F3
import train_chute as C
from suivi_simple import SuiviSimple
from train_posture_v2 import window_features

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if (HERE.parent / "csi_preprocess.py").exists() else HERE.parent / "CSI_Prep_PFE"  # dans le dépôt ou à côté
RX = ["RX1", "RX2", "RX3", "RX4"]
OFF_WIN_MS = 5000
FS, BUF_S, MIN_S, TICK_S, MARGIN_S = 50, 12.0, 8.0, 0.5, 2.0  # marge 2 s : cf. README (1 s = plus de fausses alarmes)
WIN_ETAT_S, SMOOTH, MIN_FPS = 3, 5, 40
WRAP_US = 2 ** 32


# --------------------------------------------------------------------------- réception
def udp_reader(port, ipmap, q, stop):
    """Thread UDP : (nom_RX, heure_PC, ligne) dans la file. Envoie WISEE_HELLO chaque seconde.
    Accepte l'ancien format texte et le binaire WSE1 (décodeur de l'équipe, wisee_csi/binary.py)."""
    from wisee_csi.binary import lignes_depuis_datagramme  # chemin du dépôt ajouté par main()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
    try:
        sock.bind(("0.0.0.0", port))
    except OSError as e:
        q.put((None, None, f"Port UDP {port} occupé ({e}) : arrêter l'enregistreur ou l'autre détecteur."))
        return
    sock.settimeout(0.2)
    bufs, last_hello, unknown = {}, 0.0, set()
    while not stop.is_set():
        if time.time() - last_hello >= 1.0:
            for ip in ipmap:
                try:
                    sock.sendto(b"WISEE_HELLO", (ip, port))
                except OSError:
                    pass
            last_hello = time.time()
        try:
            data, (ip, _) = sock.recvfrom(65535)
        except (socket.timeout, ConnectionResetError):  # Windows : ICMP d'un RX éteint
            continue
        if data.startswith(b"WISEE_HELLO"):
            continue
        if ip not in ipmap:  # un RX dont l'IP n'est pas dans --map : on le signale une fois
            if ip not in unknown and (b"CSI_DATA" in data or data.startswith(b"WSE1")):
                unknown.add(ip)
                q.put(("?", None, f"Trames CSI reçues de {ip}, qui n'est pas dans --map "
                                  f"(attendu : {', '.join(f'{v}={k}' for k, v in ipmap.items())}). "
                                  f"Si c'est un de vos RX : relancer avec --map ... {ip}=RXn"))
            continue
        now = time.time()
        binaire, lignes = lignes_depuis_datagramme(data)
        if binaire:  # firmware du 09/12 : paquet WSE1 de 1 à 5 trames, converti en lignes CSI_DATA
            for line in lignes:
                q.put((ipmap[ip], now, line))
            continue
        buf = bufs.get(ip, "") + data.decode("ascii", errors="replace")
        *lines, bufs[ip] = buf.split("\n")
        for line in lines:
            q.put((ipmap[ip], now, line))


class RxBuffer:
    """Trames récentes d'un RX : horodatage ESP (ms, recalé sur l'heure PC) + 128 valeurs LLTF."""

    def __init__(self):
        self.t, self.raw = collections.deque(), collections.deque()
        self.off = self.prev_esp = None
        self.offs = collections.deque()  # (heure d'arrivée, décalage) des 5 dernières secondes
        self.wraps = 0
        self.last_ms = None  # heure PC d'arrivée de la dernière trame

    def add_line(self, line, host_ts, parse_line, lltf_order):
        fr = parse_line(line)
        if fr is None or fr.raw.size < 128 or not isinstance(fr.meta.get("local_timestamp"), int):
            return
        esp = fr.meta["local_timestamp"]
        if self.prev_esp is not None and esp < self.prev_esp - WRAP_US // 2:
            self.wraps += 1  # compteur 32 bits repassé par zéro
        self.prev_esp = esp
        esp += self.wraps * WRAP_US
        # horloge ESP -> heure PC avec la latence MINIMALE des 5 dernières secondes (l'AP livre par rafales
        # et en retard) : une trame n'est jamais datée dans le futur, et un saut de l'horloge ESP
        # (redémarrage, mode économie d'énergie) est oublié au bout de 5 s
        h, off = host_ts * 1000, host_ts * 1000 - esp / 1000.0
        while self.offs and self.offs[-1][1] >= off:  # file monotone : le minimum est toujours en tête
            self.offs.pop()
        self.offs.append((h, off))
        while self.offs[0][0] < h - OFF_WIN_MS:
            self.offs.popleft()
        self.off = self.offs[0][1]
        self.add(esp / 1000.0 + self.off, lltf_order(fr.raw, fr.meta.get("secondary_channel", 0)), host_ts * 1000)

    def add(self, t_ms, raw128, arrival_ms=None):
        self.last_ms = t_ms if arrival_ms is None else arrival_ms
        self.t.append(t_ms)
        self.raw.append(np.asarray(raw128, float))
        while self.t and self.t[-1] - self.t[0] > BUF_S * 1000:
            self.t.popleft()
            self.raw.popleft()

    def span_s(self):
        return (self.t[-1] - self.t[0]) / 1000 if len(self.t) > 1 else 0.0

    def fps(self, now_ms):
        """Trames présentes dans la dernière seconde de signal (0 si le RX n'envoie plus rien depuis 1,5 s)."""
        if not self.t or now_ms - self.last_ms > 1500:
            return 0
        end = max(self.t)
        return sum(1 for t in self.t if t > end - 1000)


# --------------------------------------------------------------------------- pré-traitement
def amplitude(buf, cp, cfg, t_end, brut=False):
    """Même chaîne que csi_preprocess.process_file, sur la mémoire tampon -> amplitude filtrée [T, 47]
    (brut=True : (filtrée, non filtrée), pour les caractéristiques de chute v3)."""
    t = np.array(buf.t)
    ts, idx = np.unique(t[t <= t_end], return_index=True)
    raw = np.array(buf.raw)[t <= t_end][idx]
    keep = cp.parse_index_spec(cfg.keep_sc)
    keep = keep[np.argsort(cp.sc_freq_index(keep))]
    bad = cp.header_outlier_rows(raw) if cfg.header_check else np.zeros(len(raw), bool)
    csi, _ = cp.build_csi(raw, keep, bad, cfg.max_bad_sc_frac)
    amp = np.abs(csi)
    sos = cp.design_filter(cfg.fs, cfg.low, cfg.high, cfg.order)
    _, clean, filt, _, _ = cp._feature_pipeline(ts, amp, np.isnan(amp), cfg, sos, cfg.hampel_rel_floor)
    return (filt, clean) if brut else filt


def analyse(bufs, ck, cp, cfg):
    """-> (état prédit brut, P(chute)) sur les dernières secondes, ou None si signal insuffisant."""
    t_end = min(max(bufs[rx].t) for rx in RX)  # fin commune : le RX le plus en retard fixe l'instant analysé
    common = t_end - max(min(bufs[rx].t) for rx in RX)
    if common < (MIN_S + 0.5) * 1000:  # le détecteur de chute a besoin de 8 s communes aux 4 RX
        last = max(max(bufs[rx].t) for rx in RX)
        lag = " ".join(f"{rx} {(max(bufs[rx].t) - last) / 1000:+.1f}s" for rx in RX)
        raise ValueError(f"RX décalés, {common / 1000:.1f} s en commun ({lag})")
    return predire(ck, [amplitude(bufs[rx], cp, cfg, t_end, brut=True) for rx in RX])


def predire(ck, both):
    """both : (filtrée, non filtrée) par RX -> (état brut, P(chute)) MARGIN_S avant la fin commune."""
    n = min(len(f) for f, _ in both)
    amps, cleans = [f[-n:] for f, _ in both], [c[-n:] for _, c in both]  # même fin -> alignés
    b = n - int(MARGIN_S * FS)
    etat = ck["etat"].predict(window_features(amps, b - WIN_ETAT_S * FS, b)[None])[0]
    e = C.energy(amps)
    c = len(e) - int(MARGIN_S / C.STEP_S) - C.W // 2
    x = F3.features(amps, cleans, e, c) if ck.get("features") == "v3" else C.features(e, c)
    return etat, ck["chute"].predict_proba(x[None])[0, 1]


# --------------------------------------------------------------------------- source rejouée
def replay(take, q, stop, speed):
    """Rejoue RX1-4.csv d'une prise enregistrée comme s'ils arrivaient en direct."""
    frames = []
    for rx in RX:
        for row in csv.reader(open(take / f"{rx}.csv")):
            if len(row) == 129:
                frames.append((float(row[0]), rx, row[1:]))
    frames.sort(key=lambda f: f[0])
    t0_rec, t0 = frames[0][0], time.time()
    for t_rec, rx, vals in frames:
        if stop.is_set():
            return
        delay = t0 + (t_rec - t0_rec) / 1000 / speed - time.time()
        if delay > 0:
            time.sleep(delay)
        q.put((rx, t0 + (t_rec - t0_rec) / 1000, vals))
    q.put((None, None, "fin de la prise rejouée"))


# --------------------------------------------------------------------------- boucle principale
def main():
    ap = argparse.ArgumentParser(description="Détection temps réel de la posture (CSI WiFi)")
    ap.add_argument("--udp", type=int, default=5005)
    ap.add_argument("--map", nargs="*", default=[f"192.168.4.{201 + i}={rx}" for i, rx in enumerate(RX)],
                    metavar="IP=RX")
    ap.add_argument("--model", default=str(HERE / "modele_complet_v2.joblib"))
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--seuil", type=float, default=None, help="seuil de P(chute) (défaut : celui du modèle, 0.05 pour la v2)")
    ap.add_argument("--bip", action="store_true", help="bip sonore à chaque alerte (Windows)")
    ap.add_argument("--rejouer", help="dossier de prise (RX1-4.csv) à rejouer au lieu de l'UDP")
    ap.add_argument("--vitesse", type=float, default=1.0, help="--rejouer : vitesse de lecture")
    a = ap.parse_args()

    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "acquisition/python"))
    import csi_preprocess as cp
    from export_csv import lltf_standard_order
    from wisee_csi.parser import parse_line
    cfg = cp.Config(normalize="none")
    ck = joblib.load(a.model)  # pickle : ne charger que des modèles produits par l'équipe
    seuil = a.seuil if a.seuil is not None else ck["seuil"]

    q, stop = queue.Queue(), threading.Event()
    if a.rejouer:
        src = threading.Thread(target=replay, args=(Path(a.rejouer), q, stop, a.vitesse), daemon=True)
        print(f"Rejoue {a.rejouer} (x{a.vitesse})")
    else:
        ipmap = dict(m.split("=", 1) for m in a.map)
        src = threading.Thread(target=udp_reader, args=(a.udp, ipmap, q, stop), daemon=True)
        print(f"Écoute UDP {a.udp} : " + ", ".join(f"{rx}={ip}" for ip, rx in ipmap.items()))
    src.start()
    print(f"Seuil chute {seuil} · analyse toutes les {TICK_S} s · Ctrl+C pour arrêter\n")

    bufs = {rx: RxBuffer() for rx in RX}
    hist = collections.deque(maxlen=SMOOTH)
    (HERE / "journaux").mkdir(exist_ok=True)
    journal = open(HERE / "journaux" / f"journal_temps_reel_{time.strftime('%Y%m%d_%H%M%S')}.csv", "w", newline="",
                   encoding="utf-8")
    jw = csv.writer(journal)
    jw.writerow(["heure", "posture", "etat_piece", "p_chute", "evenement"] + [f"fps_{rx}" for rx in RX])
    suivi = SuiviSimple(seuil, TICK_S)
    next_tick, t_start = time.time() + TICK_S, time.time()
    try:
        while True:
            try:
                rx, ts, payload = q.get(timeout=0.05)
                if rx is None:  # port occupé ou fin de la prise rejouée
                    print("\n" + payload)
                    break
                elif rx == "?":  # information (IP inconnue) : on continue
                    print("\n  ATTENTION : " + payload)
                elif a.rejouer:
                    bufs[rx].add(ts * 1000, [float(v) for v in payload])
                elif payload.strip():
                    bufs[rx].add_line(payload, ts, parse_line, lltf_standard_order)
            except queue.Empty:
                pass
            now = time.time()
            if now < next_tick:
                continue
            next_tick += TICK_S
            # horloge des trames : l'heure PC en direct, la dernière trame rejouée en mode --rejouer
            clock_ms = max((b.t[-1] for b in bufs.values() if b.t), default=0) if a.rejouer else now * 1000
            fps = [bufs[r].fps(clock_ms) for r in RX]
            hdr = time.strftime("%H:%M:%S") + "  " + " ".join(f"{r} {f:3d}/s" for r, f in zip(RX, fps))
            if min(bufs[r].span_s() for r in RX) < MIN_S:
                sys.stdout.write(f"\r{hdr}  | remplissage ({now - t_start:4.1f} s)...      ")
                sys.stdout.flush()
                continue
            if min(fps) < MIN_FPS:
                sys.stdout.write(f"\r{hdr}  | signal insuffisant ({RX[int(np.argmin(fps))]})      ")
                sys.stdout.flush()
                jw.writerow([time.strftime("%H:%M:%S"), "signal_insuffisant", "", "", ""] + fps)
                continue
            try:
                etat, p = analyse(bufs, ck, cp, cfg)
            except Exception as e:  # tampon trop troué : on attend la suite plutôt que de s'arrêter
                sys.stdout.write(f"\r{hdr}  | analyse impossible ({e})      ")
                jw.writerow([time.strftime("%H:%M:%S"), "analyse_impossible", "", "", str(e)] + fps)
                continue
            hist.append(etat)
            nom = ck["states"][np.bincount(list(hist)).argmax()]
            posture, event = suivi.update(clock_ms / 1000, nom, p)
            sys.stdout.write(f"\r{hdr}  | {posture.upper():<9} | P(chute) {p:.2f}      ")
            sys.stdout.flush()
            if event:  # ALERTE CHUTE
                detail = f"(il y a ~5 s, P = {p:.2f})" if event == "ALERTE CHUTE" else ""
                print(f"\n{'!' * 60}\n  {event}  {time.strftime('%H:%M:%S')}  {detail}\n{'!' * 60}")
                if a.bip and os.name == "nt":
                    import winsound
                    winsound.Beep(1500, 600)
            jw.writerow([time.strftime("%H:%M:%S"), posture, nom, f"{p:.3f}", event or ""] + fps)
            journal.flush()
    except KeyboardInterrupt:
        pass
    stop.set()
    journal.close()
    print(f"\nJournal : {journal.name}")


if __name__ == "__main__":
    main()
