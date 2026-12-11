# WISEE – scripts d'acquisition, d'export et d'outillage

Tous les scripts Python de la partie acquisition. Sur le PC d'acquisition, une copie de travail se trouve dans
`PFE\code\wisee\` (avec son `venv`) ; ce dossier-ci est la version de référence versionnée.

```
 RX1..RX4 ──UDP (WSE1 binaire ou texte)──► record_multi.py ──► RXn.txt (lignes CSI_DATA) ──► export_csv.py ──► RXn.csv
                                              ▲                                                     (129 colonnes)
                         enregistrer_classe.py (scénarios guidés, voix, labels.csv, protocole.json)
                                              │
                         copier_vers_depot.py ──► acquisition/data/<date>/[<variante>/]<activité>_<NNN>/ ──► index_data.py
```

## Fichiers

| Fichier | Rôle |
|---|---|
| **Enregistrement** | |
| `record_multi.py` | Enregistre N récepteurs (UDP ou série) ; accepte le format binaire WSE1 (firmware du 09/12) et l'ancien texte ; trames/s, pertes, synchronisation, export CSV |
| `enregistrer_classe.py` | Séances guidées : `test`, `vide`, `localisation`, `prises` (plan `ORDRE_PRISES_*.md`), `aveugle`, `position`… avec annonces vocales, `labels.csv` et `protocole.json` |
| `copier_vers_depot.py` | Copie une campagne du PC vers `acquisition/data/` au format du dépôt (numéros à la suite, ancienne prise reconnue) ; `--avec-tests` pour les tests de réception |
| `export_csv.py` | `.txt` bruts -> `RXn.csv` (format équipe IA) |
| **Format et décodage** | |
| `wisee_csi/binary.py` | Format binaire WSE1 : `decode_paquet`, `lignes_depuis_datagramme` (à utiliser aussi dans `temps_reel.py`) |
| `wisee_csi/parser.py` | Décode les lignes `CSI_DATA` (format ESP32-S3 et C5/C6) |
| `wisee_csi/metrics.py`, `channel_model.py` | Indicateurs de qualité ; modèle de canal du simulateur |
| **Données** | |
| `index_data.py` | Régénère `data/index.csv` (une ligne par prise, toutes dates) |
| `reorganiser_data.py` | Réorganisation du 09/12/2026 (exécutée une fois, gardée pour mémoire) |
| `modele_prises.py` | Petit modèle de test (k plus proches voisins, numpy seul) appris sur les prises courtes |
| **Réseau et diagnostic** | |
| `diag_udp.py` | Envoie `WISEE_HELLO` à un RX et affiche les datagrammes reçus (taille, décodables ?) pendant 10 s |
| `audit_reseau.ps1` | Audit Windows : interface Wi-Fi, routes, pings des RX, appareils sur WISEE_CSI, Wi-Fi environnants, déconnexions |
| `simulate_esp32.py` | Faux ESP32-S3 en UDP (`--binaire` pour le format WSE1) ; permet de tout tester sans carte |
| `record_csi.py`, `analyze_session.py`, `compare_sessions.py` | Outils de la v0.1 (1 récepteur, série) |
| `tests/` | `python -m unittest discover tests` : parseur, format binaire (dont équivalence sur de vraies trames), module C du firmware, chaîne UDP de bout en bout |

## Installation (Windows, PowerShell) : **Python 3.12** pour tout le groupe

```
cd <depot>\acquisition\python
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest discover tests        # doit afficher OK
```

## Démo sans matériel (2 terminaux)

Terminal 1, l'enregistreur :
```
python record_csi.py --udp 5005 --duration 65 --note "test simulateur"
```
Terminal 2, le faux ESP32 (1 % de pertes et 2 ms de gigue pour faire réaliste) :
```
python simulate_esp32.py --scenario "empty:8,walk:8,sit:20,fall:2,lying:20" --loss 0.01 --jitter-ms 2
```
Puis on analyse :
```
python analyze_session.py data\session_XXXXXXXX_XXXXXX.txt --labels data\sim_labels.csv
```
Les figures et le rapport sont dans `reports\session_…\`. 

Activités disponibles dans le scénario : `empty`, `stand`, `sit`, `walk`, `fall`, `lying`.

## Avec un vrai ESP32-S3

1. Flasher `esp-csi/examples/get-started/csi_send` sur une carte et `csi_recv` sur l'autre (ESP-IDF **5.5.5**).
2. Fermer `idf.py monitor`, puis lancer :
```
python record_csi.py --serial COM6 --duration 300 --note "piece vide, salle XXX, emetteur a 3 m"
python analyze_session.py data\session_XXXXXXXX_XXXXXX.txt
```
Les lignes de log d'ESP-IDF (`I (…) csi_recv: …`) sont ignorées par le parseur.

## Ce que montre l'exemple de simulation (`reports/simulation_avant_materiel/report.md`)

- L'enregistreur détecte **exactement** les pertes injectées : 54 trames perdues par le simulateur, 54 comptées, soit 0,93 %.
- Il repère automatiquement les **14 sous-porteuses à masquer** (DC et bandes de garde) parmi les 128 du HT-LTF.
- L'indice de mouvement sépare nettement la marche et la chute (indice moyen de 0,11 à 0,18) de l'immobilité (environ 0,03).
- Sur les phases immobiles, la respiration simulée (15/min) est retrouvée : **15,0 respirations/min**.

**Limite importante** : ces chiffres valident **le logiciel**, pas la détection réelle. Le canal est synthétique,
et la personne immobile y est presque indiscernable de la pièce vide avec cet indice simple. Les vraies
performances se mesureront sur les enregistrements ESP32 avec le même script.

## Limites connues (v0.1)

- Le simulateur ne modélise ni le bruit réel, ni les interférences, ni les variations du gain automatique, ni plusieurs personnes.
- L'indice de mouvement est volontairement simple : c'est une référence, pas le futur modèle de détection.
- Le firmware `csi_recv` envoie sur le port série. L'envoi en UDP depuis l'ESP32 reste à écrire.
- Il n'y a pas encore d'affichage temps réel : l'analyse se fait hors ligne.

## Démo de la soutenance intermédiaire (dossier `demo/`)

Tout est dans `demo/` : le script `demo_soutenance.py`, les lanceurs `LANCER_DEMO.bat` et `REFAIRE_ANALYSE.bat`,
les dossiers de données et de résultats, et **`demo/README_DEMO.md`** qui explique toute la démarche.

`record_multi.py` accepte maintenant `--name` (nom du dossier de session, jamais écrasé).
