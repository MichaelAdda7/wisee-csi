# -*- coding: utf-8 -*-
"""Compile le module C du firmware (wisee_paquet.c) sur le PC et verifie que Python relit ses paquets."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from wisee_csi.binary import decode_paquet, encode_paquet  # noqa: E402
from tests.test_binary import trames_test  # noqa: E402

_ICI = os.path.dirname(os.path.abspath(__file__))
# depot : acquisition/firmware ; PC d'acquisition : PFE/code/firmware
FW = next((d for d in (os.path.normpath(os.path.join(_ICI, "..", "..", "firmware")),
                       os.path.normpath(os.path.join(_ICI, "..", "..", "..", "..", "firmware")))
           if os.path.isdir(os.path.join(d, "tests_hote"))), "")


class TestPaquetC(unittest.TestCase):

    def test_paquet_c_relu_par_python(self):
        if not shutil.which("gcc"):
            self.skipTest("gcc absent")
        main = os.path.join(FW, "csi_recv_udp", "main")
        with tempfile.TemporaryDirectory() as d:
            exe, sortie = os.path.join(d, "t"), os.path.join(d, "paquet.bin")
            r = subprocess.run(["gcc", "-std=c11", "-Wall", "-Werror", "-I", main,
                                os.path.join(FW, "tests_hote", "test_paquet.c"), os.path.join(main, "wisee_paquet.c"),
                                "-o", exe], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(subprocess.run([exe, sortie]).returncode, 0)
            data = open(sortie, "rb").read()
        self.assertEqual(data, encode_paquet(3, trames_test()))
        self.assertEqual(len(decode_paquet(data)), 5)


if __name__ == "__main__":
    unittest.main()
