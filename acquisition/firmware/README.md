# Firmwares ESP32-S3 (ESP-IDF 5.5.5)

| Dossier | Carte | Rôle |
|---|---|---|
| `csi_recv_udp/` | RX1..RX4 | Mesure le CSI des trames de S et l'envoie au PC en UDP (format binaire WSE1). **Seule différence entre les 4 cartes : `#define RX_ID`** (ligne 45 de `main/app_main.c`, IP = 192.168.4.200 + RX_ID) |
| `wisee_ap/` | carte de secours | Point d'accès `WISEE_CSI`, canal 11, 40 MHz (secondaire en dessous), 192.168.4.1, 6 appareils max |
| `tests_hote/` | PC | `test_paquet.c` : compile `wisee_paquet.c` avec gcc et vérifie le paquet ; lancé par `python/tests/test_paquet_c.py` |
| `docs/` | — | Design et plan du reflash du 09/12/2026 (pourquoi, décisions, format octet par octet) |
| `README_UDP.md` | — | **Procédure complète** : ouvrir ESP-IDF, flasher, connecter le PC, enregistrer, dépannage |

L'émetteur **S** utilise `csi_send` d'esp-csi **sans modification** : il n'est pas dans ce dépôt.

## Format WSE1 (récepteur -> PC), en bref

- Paquet UDP = en-tête 8 o (`"WSE1"`, version 1, rx_id, n_trames, réserve) + 1 à 5 trames de 288 o (max 1 448 o).
- Trame = numéro de trame de S, `local_timestamp`, champs radio (rssi, canal secondaire…), puis les **128 valeurs du LLTF**
  en int16, ordre brut de l'ESP32, déjà compensées du gain (exactement les 128 premières valeurs de l'ancienne ligne texte).
- Décodage PC : `python/wisee_csi/binary.py` (`decode_paquet`, `lignes_depuis_datagramme`) -> lignes `CSI_DATA` identiques.
- Retour à l'ancien format texte : `#define WISEE_FORMAT_TEXTE 1` dans `csi_recv_udp/main/app_main.c`, puis reflasher.

## Flasher (résumé ; détails dans README_UDP.md)

```
. C:\Espressif\tools\Microsoft.v5.5.5.PowerShell_profile.ps1
cd firmware\wisee_ap      ; idf.py build ; idf.py -p COMx flash monitor
cd ..\csi_recv_udp        ; idf.py build
(Get-Content main\app_main.c) -replace '^#define RX_ID\s+\d', '#define RX_ID 1' | Set-Content main\app_main.c
idf.py -p COMy flash monitor          # puis RX_ID 2, 3, 4 avec le port de chaque carte
```

Ordre d'allumage pour les mesures : point d'accès, puis S, puis les RX **pièce vide** (chaque RX fixe son gain sur les
100 premières trames de S), puis une pièce vide enregistrée.
