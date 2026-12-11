# -*- coding: utf-8 -*-
"""
Format binaire WSE1 envoye par csi_recv_udp (depuis le 09/12/2026) et sa conversion en lignes CSI_DATA.

Paquet UDP (little-endian) : en-tete 8 o ("WSE1", version 1, rx_id, n_trames 1..5, reserve)
puis n_trames x 288 o. Trame : seq u32 (compteur de S), local_timestamp u32, sig_len u16, len_orig u16,
rssi i8, noise_floor i8, 16 x u8 (rate, sig_mode, mcs, cwb, smoothing, not_sounding, aggregation, stbc,
fec_coding, sgi, ampdu_cnt, channel, secondary_channel, ant, first_word_invalid, n_valeurs), 2 o de reserve,
puis 128 x int16 : le LLTF dans l'ordre brut de l'ESP32 (comme les 128 premieres valeurs des anciennes lignes).

decode_paquet() redonne des lignes CSI_DATA au format exact de l'ancien firmware, avec len = 128 :
export_csv.py, parser.py et tout le reste fonctionnent sans modification.
"""
import struct

MAGIC = b"WSE1"
VERSION = 1
TAILLE_ENTETE = 8
TAILLE_TRAME = 288
N_VALEURS = 128
MAX_TRAMES = 5
MAC_S = "1a:00:00:00:00:00"

_ENTETE = struct.Struct("<4sBBBB")
_TRAME = struct.Struct("<IIHHbb16B2x%dh" % N_VALEURS)
_OCTETS = ["rate", "sig_mode", "mcs", "cwb", "smoothing", "not_sounding", "aggregation", "stbc",
           "fec_coding", "sgi", "ampdu_cnt", "channel", "secondary_channel", "ant", "first_word_invalid"]
assert _ENTETE.size == TAILLE_ENTETE and _TRAME.size == TAILLE_TRAME


def encode_paquet(rx_id, trames):
    """rx_id, liste de 1 a 5 trames (dict : champs + 'valeurs' = 128 entiers) -> octets du paquet."""
    if not 1 <= len(trames) <= MAX_TRAMES:
        raise ValueError("1 a %d trames par paquet" % MAX_TRAMES)
    out = [_ENTETE.pack(MAGIC, VERSION, rx_id, len(trames), 0)]
    for t in trames:
        v = list(t["valeurs"])
        if len(v) != N_VALEURS:
            raise ValueError("%d valeurs attendues" % N_VALEURS)
        out.append(_TRAME.pack(t["seq"], t["local_timestamp"], t["sig_len"], t["len_orig"], t["rssi"],
                               t["noise_floor"], *[t[k] for k in _OCTETS], N_VALEURS, *v))
    return b"".join(out)


def _ligne(c):
    """Ligne CSI_DATA dans l'ordre exact de l'ancien firmware (rx_state = sig_mode, comme avant)."""
    tete = [c[0], MAC_S, c[4], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15], c[5], c[16],
            c[17], c[18], c[1], c[19], c[2], c[7], N_VALEURS, c[20]]
    vals = c[-N_VALEURS:]
    return 'CSI_DATA,%s,"[%s]"' % (",".join(str(x) for x in tete), ",".join(str(x) for x in vals))


def decode_paquet(data):
    """Octets d'un paquet WSE1 -> liste de lignes CSI_DATA (sans fin de ligne), ou None s'il est invalide."""
    if len(data) < TAILLE_ENTETE:
        return None
    magic, version, _rx, n, _ = _ENTETE.unpack_from(data, 0)
    if magic != MAGIC or version != VERSION or not 1 <= n <= MAX_TRAMES:
        return None
    if len(data) != TAILLE_ENTETE + n * TAILLE_TRAME:
        return None
    lignes = []
    for i in range(n):
        c = _TRAME.unpack_from(data, TAILLE_ENTETE + i * TAILLE_TRAME)
        if c[21] != N_VALEURS:
            return None
        lignes.append(_ligne(c))
    return lignes


def lignes_depuis_datagramme(data):
    """(True, lignes) si le datagramme est un paquet binaire valide, sinon (False, []) :
    l'appelant traite alors le datagramme comme du texte (ancien firmware)."""
    lignes = decode_paquet(data) if data[:4] == MAGIC else None
    return (True, lignes) if lignes is not None else (False, [])


def trame_depuis_ligne(ligne):
    """Ligne CSI_DATA (ancien format) -> dict de trame (pour les tests et le simulateur)."""
    from .parser import parse_line
    fr = parse_line(ligne)
    if fr is None:
        raise ValueError("ligne CSI_DATA invalide")
    m = fr.meta
    t = {k: m[k] for k in ("rssi", "rate", "sig_mode", "mcs", "smoothing", "not_sounding", "aggregation", "stbc",
                           "fec_coding", "sgi", "noise_floor", "ampdu_cnt", "channel", "secondary_channel",
                           "local_timestamp", "ant", "sig_len")}
    t["local_timestamp"] = m["local_timestamp"] & 0xFFFFFFFF   # l'ancien firmware l'imprimait en int signe
    t.update({"seq": m["id"], "cwb": m["bandwidth"], "len_orig": m["len"],
              "first_word_invalid": m["first_word"], "valeurs": [int(x) for x in fr.raw[:N_VALEURS]]})
    return t
