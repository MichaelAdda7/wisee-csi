# -*- coding: utf-8 -*-
"""Bout en bout : simulate_esp32.py --binaire -> record_multi.py --udp -> RX1.csv (5 s, port local)."""
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest

PY = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


class TestUdpBinaire(unittest.TestCase):

    def test_simulateur_binaire_vers_record_multi(self):
        port = random.randint(20000, 40000)
        with tempfile.TemporaryDirectory() as d:
            rec = subprocess.Popen([sys.executable, os.path.join(PY, "record_multi.py"), "--udp", str(port),
                                    "--map", "127.0.0.1=RX1", "--duration", "5", "--outdir", d, "--name", "t"],
                                   cwd=PY, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            time.sleep(0.5)
            sim = subprocess.Popen([sys.executable, os.path.join(PY, "simulate_esp32.py"), "--binaire",
                                    "--port", str(port), "--rate", "100", "--scenario", "empty:7",
                                    "--labels", os.path.join(d, "l.csv")],
                                   cwd=PY, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            _, err = rec.communicate(timeout=60)
            sim.kill()
            sim_err = sim.communicate()[1]
            self.assertEqual(rec.returncode, 0, err)
            self.assertNotIn("unrecognized arguments", sim_err)
            s = json.load(open(os.path.join(d, "t", "summary.json")))["receivers"]["RX1"]
            self.assertGreater(s["mean_fps"], 80)
            self.assertEqual(s["bad_lines"], 0)
            with open(os.path.join(d, "t", "RX1.csv")) as fh:
                lignes = fh.read().splitlines()
            self.assertGreater(len(lignes), 300)
            self.assertTrue(all(len(l.split(",")) == 129 for l in lignes))


if __name__ == "__main__":
    unittest.main()
