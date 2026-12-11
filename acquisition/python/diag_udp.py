# -*- coding: utf-8 -*-
"""Diagnostic : envoie WISEE_HELLO a un RX et affiche ce qui arrive sur le port UDP 5005 (10 s).
Usage : venv\\Scripts\\python.exe diag_udp.py 192.168.4.201"""
import socket
import sys
import time

from wisee_csi.binary import decode_paquet

ip = sys.argv[1] if len(sys.argv) > 1 else "192.168.4.201"
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", 5005))
s.settimeout(0.5)
n, tailles, bons, t0, last = 0, {}, 0, time.time(), 0
while time.time() - t0 < 10:
    if time.time() - last >= 1:
        try:
            s.sendto(b"WISEE_HELLO", (ip, 5005))
        except OSError as e:
            print("envoi HELLO impossible :", e)
        last = time.time()
    try:
        data, src = s.recvfrom(65535)
    except socket.timeout:
        continue
    except ConnectionResetError:
        print("le PC recoit une erreur ICMP : RX injoignable ?")
        continue
    n += 1
    tailles[len(data)] = tailles.get(len(data), 0) + 1
    ok = decode_paquet(data) is not None
    bons += ok
    if n <= 3:
        print("datagramme de %s : %d octets, debut %r, decodable : %s" % (src[0], len(data), data[:12], ok))
print("Total : %d datagrammes en 10 s, %d decodables ; tailles : %s" % (n, bons, tailles))
