# -*- coding: utf-8 -*-
"""
Séance de localisation complète, faisable SEUL : toutes les prises s'enchaînent, guidées à la voix,
sans revenir au PC entre deux prises (seulement si une prise est ratée).

    python seance_localisation.py --montage S_milieu --sujet P1

Déroulé par défaut (environ 35 min) :
  1. test de réception (20 s) ............ arrêt immédiat si un RX reçoit mal
  2. pièce vide (1 min) .................. 20 s pour sortir de la zone
  3. ordres 1, 2, 3 (environ 6 min chacun) : la voix annonce chaque croix
  4. pièce vide (1 min)
  5. séquence mystère = ordre 4 ........... un ordre que la calibration n'a jamais vu :
                                            c'est sur lui qu'on mesure le modèle

Chaque prise est enregistrée SÉPARÉMENT, exactement comme avec enregistrer_classe.py (même dossier,
mêmes fichiers) : une prise ratée ne gâche pas les autres, et le modèle peut être testé sur un ordre
qu'il n'a pas vu. Pour la mesure, la calibration est faite sur les ordres 1-3 seulement.

Après chaque prise, les trames/s de chaque RX sont vérifiées : sous --fps-min, la voix prévient et
le script attend au PC (Entrée = refaire la prise, c = continuer quand même, q = arrêter).

Options utiles : --ordres 1 2 (calibration plus courte, moins précise), --mystere 0 (sans séquence
mystère), --sans-test, --pause 30, --compte-vide 30, --essai (affiche le déroulé sans rien enregistrer).
Les autres options (--date, --racine, --rx) sont passées telles quelles à enregistrer_classe.py.
"""
import argparse
import datetime as dt
import glob
import json
import os
import subprocess
import sys
import time

import enregistrer_classe as ec

ICI = os.path.dirname(os.path.abspath(__file__))


def parler(voix, texte):
    """Dit le texte et attend qu'il soit fini (la voix suivante coupe la précédente)."""
    print(">> " + texte)
    voix.dire(texte)
    time.sleep(0.5 + 0.075 * len(texte))


def resumes(camp):
    return set(glob.glob(os.path.join(camp, "**", "summary.json"), recursive=True))


def controle(chemin, fps_min, rx):
    """Trames/s de chaque RX dans la prise qui vient d'être enregistrée -> (ok, texte, RX faibles)."""
    try:
        r = json.load(open(chemin, encoding="utf-8")).get("receivers", {})
    except (OSError, ValueError):
        return False, "pas de résumé", rx
    fps = {n: float(v.get("mean_fps", 0)) for n, v in r.items()}
    faibles = [n for n in rx if fps.get(n, 0) < fps_min]
    texte = "  ".join("%s %.0f/s" % (n, fps.get(n, 0)) for n in rx)
    return not faibles, texte, faibles


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--montage", required=True)
    ap.add_argument("--sujet", default="P1")
    ap.add_argument("--ordres", nargs="+", type=int, default=[1, 2, 3], help="ordres de calibration")
    ap.add_argument("--mystere", type=int, default=4, help="ordre de la séquence mystère (0 = aucune)")
    ap.add_argument("--sans-test", action="store_true")
    ap.add_argument("--pause", type=float, default=20, help="secondes de repos entre deux prises")
    ap.add_argument("--compte-vide", type=int, default=20, help="secondes pour sortir avant la pièce vide")
    ap.add_argument("--fps-min", type=float, default=50)
    ap.add_argument("--date", default=dt.date.today().isoformat())
    ap.add_argument("--racine", default=os.path.join(ICI, "data"))
    ap.add_argument("--rx", nargs="+", default=ec.RX_TOUS)
    ap.add_argument("--map", nargs="*", default=[], help="IP=NOM, pour les essais avec simulate_esp32.py")
    ap.add_argument("--essai", action="store_true")
    args = ap.parse_args()
    if args.mystere and args.mystere in args.ordres:
        raise SystemExit("la séquence mystère doit être un ordre absent de la calibration")

    # (nom affiché, bloc, options, phrase pour annoncer la prise suivante)
    def ordre(o):
        premier = ec.epeler(ec.ORDRES[o].split()[0])
        return ["localisation", "--sujet", args.sujet, "--ordre", str(o), "--compte", "10"], \
            "Placez-vous debout sur la croix %s." % premier
    etapes = []
    if not args.sans_test:
        etapes.append(("test de réception", ["test", "--compte", "5"], "Test de réception."))
    vide = (["vide", "--compte", str(args.compte_vide)], "Pièce vide : sortez de la zone.")
    etapes.append(("pièce vide", *vide))
    for o in args.ordres:
        etapes.append(("calibration, ordre %d" % o, *ordre(o)))
    etapes.append(("pièce vide", *vide))
    if args.mystere:
        etapes.append(("séquence mystère (ordre %d)" % args.mystere, *ordre(args.mystere)))

    commun = ["--une-fois", "--montage", args.montage, "--date", args.date, "--racine", args.racine,
              "--rx", *args.rx] + (["--map", *args.map] if args.map else [])
    rx = [m.split("=", 1)[1] for m in args.map] if args.map else args.rx
    print("Déroulé :")
    for k, (nom, opts, _) in enumerate(etapes, 1):
        print("  %d. %-32s enregistrer_classe.py %s" % (k, nom, " ".join(opts)))
    if args.essai:
        return

    camp = ec.dossier_campagne(args)
    voix = ec.Annonceur()
    try:
        parler(voix, "Séance de localisation, %d prises, environ %d minutes. Je vous guide à la voix."
               % (len(etapes), round(sum(1 if o[0] in ("test", "vide") else 6 for _, o, _ in etapes) + 1)))
        k = 0
        while k < len(etapes):
            nom, opts, consigne = etapes[k]
            if k > 0:
                parler(voix, "Prochaine étape : %s. %s Départ dans %d secondes environ."
                       % (nom, consigne, args.pause))
                time.sleep(args.pause)
            avant = resumes(camp)
            subprocess.run([sys.executable, os.path.join(ICI, "enregistrer_classe.py"), *opts, *commun], cwd=ICI)
            nouveaux = sorted(resumes(camp) - avant, key=os.path.getmtime)
            ok, texte, faibles = controle(nouveaux[-1], args.fps_min, rx) if nouveaux else (False, "aucune trame", rx)
            print("   contrôle : %s" % texte)
            if ok:
                k += 1
                continue
            parler(voix, "Attention, %s reçoit mal. Revenez au PC." % " et ".join(faibles))
            r = input("   %s : Entrée = refaire la prise, c = continuer quand même, q = arrêter : " % nom)
            if r.strip().lower() == "q":
                break
            if r.strip().lower() == "c":
                k += 1
        else:
            parler(voix, "Séance terminée. Merci.")
            print("\nPrises dans %s. Ensuite : copier_vers_depot.py %s, puis git push."
                  % (camp, os.path.basename(camp)))
    except KeyboardInterrupt:
        print("\nArrêt.")
    finally:
        voix.fermer()


if __name__ == "__main__":
    main()
