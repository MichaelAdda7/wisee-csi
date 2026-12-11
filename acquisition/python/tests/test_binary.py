# -*- coding: utf-8 -*-
"""Format binaire WSE1 (firmware csi_recv_udp) : python -m unittest tests.test_binary"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from wisee_csi.parser import parse_line  # noqa: E402
from export_csv import lltf_standard_order  # noqa: E402
from wisee_csi.binary import (encode_paquet, decode_paquet, trame_depuis_ligne,  # noqa: E402
                              lignes_depuis_datagramme)

ICI = os.path.dirname(os.path.abspath(__file__))
VRAIES = os.path.normpath(os.path.join(ICI, "..", "..", "..", "..", "wisee", "data",
                                       "CLASSE_2026-12-07_S_milieu", "01_vide", "vide_001", "RX1.txt"))


def trames_test():
    t = []
    for k in range(1, 6):
        t.append({"seq": k, "local_timestamp": 4294967000, "sig_len": 47, "len_orig": 384, "rssi": -55,
                  "noise_floor": -95, "rate": 11, "sig_mode": 1, "mcs": 0, "cwb": 1, "smoothing": 1,
                  "not_sounding": 1, "aggregation": 0, "stbc": 0, "fec_coding": 0, "sgi": 0, "ampdu_cnt": 0,
                  "channel": 11, "secondary_channel": 2, "ant": 0, "first_word_invalid": 1,
                  "valeurs": list(range(-64, 64))})
    return t


class TestBinaire(unittest.TestCase):

    def test_aller_retour(self):
        t = trames_test()
        p = encode_paquet(3, t)
        self.assertEqual(len(p), 1448)
        lignes = decode_paquet(p)
        self.assertEqual(len(lignes), 5)
        for k, l in enumerate(lignes):
            fr = parse_line(l)
            self.assertIsNotNone(fr)
            self.assertEqual(fr.meta["id"], k + 1)
            self.assertEqual(fr.meta["len"], 128)
            self.assertEqual(fr.meta["rx_state"], fr.meta["sig_mode"])
            self.assertEqual(fr.meta["local_timestamp"], 4294967000)
            self.assertEqual(fr.meta["secondary_channel"], 2)
            self.assertEqual(fr.meta["rssi"], -55)
            self.assertEqual(fr.raw.tolist(), list(range(-64, 64)))

    def test_equivalence_vraies_lignes(self):
        if not os.path.exists(VRAIES):
            self.skipTest("prise du 07/12 absente : " + VRAIES)
        n = 0
        with open(VRAIES, encoding="ascii", errors="replace") as fh:
            contenu = fh.readlines()
        for brut in contenu:
            l = brut.split("\t", 1)[-1].strip()
            orig = parse_line(l)
            if orig is None:
                continue
            dec = parse_line(decode_paquet(encode_paquet(1, [trame_depuis_ligne(l)]))[0])
            sec = orig.meta["secondary_channel"]
            self.assertEqual(lltf_standard_order(dec.raw, sec).tolist(), lltf_standard_order(orig.raw, sec).tolist())
            for k, v in orig.meta.items():
                if k not in ("len",):
                    self.assertEqual(dec.meta[k], v, k)
            n += 1
            if n == 50:
                break
        self.assertEqual(n, 50)

    def test_horodatage_negatif_ancien_format(self):
        # l'ancien firmware imprimait local_timestamp en int signe (negatif apres ~35 min)
        ligne = decode_paquet(encode_paquet(1, trames_test()[:1]))[0].replace(",4294967000,", ",-296,")
        t = trame_depuis_ligne(ligne)
        self.assertEqual(t["local_timestamp"], 4294967000)

    def test_paquet_corrompu(self):
        p = encode_paquet(3, trames_test())
        self.assertIsNone(decode_paquet(b""))
        self.assertIsNone(decode_paquet(b"XXXX" + p[4:]))
        self.assertIsNone(decode_paquet(p[:6] + bytes([0]) + p[7:8]))
        self.assertIsNone(decode_paquet(p[:6] + bytes([6]) + p[7:]))
        self.assertIsNone(decode_paquet(p[:1000]))
        self.assertEqual(lignes_depuis_datagramme(b"CSI_DATA,1,2,3"), (False, []))

    def test_datagramme_mixte(self):
        ok, lignes = lignes_depuis_datagramme(encode_paquet(2, trames_test()))
        self.assertTrue(ok)
        self.assertEqual(len(lignes), 5)
        self.assertEqual(lignes_depuis_datagramme(b'CSI_DATA,0,94:d9:b3:80:8c:81,-30\n'), (False, []))


if __name__ == "__main__":
    unittest.main()
