# Tournage de la vidéo de démonstration — check-list

Même salle et même montage que le 09/12 au soir. Modèles : localisation LDA de Jérémy réentraînée sur place,
posture/chute de Maxime (seuil 0,20). Durée totale ≈ 45 min (calibration ≈ 30 min, tournage ≈ 10 min).

## 1. Montage (avant d'allumer quoi que ce soit)

- [ ] Zone 4 × 4 m, cases A1–D4 marquées au sol (A1 = origine, colonnes A→D, rangées 1→4).
- [ ] **Chaque carte au même coin que le 09/12** (le modèle de Maxime reconnaît les cartes par leur adresse) :

| Coin | Carte (étiquette) | Adresse |
|---|---|---|
| A1 | RX3 | 192.168.4.203 |
| A4 | RX2 | 192.168.4.202 |
| D4 | RX1 | 192.168.4.201 |
| D1 | RX4 | 192.168.4.204 |

- [ ] Récepteurs à 0,75–0,80 m, antennes orientées comme le 09/12 au soir (celles du côté D avaient été réorientées).
- [ ] Émetteur S **au centre** (entre B2/B3/C2/C3), à 0,80 m.
- [ ] Point d'accès (ESP32) **hors du carré**, sur secteur.
- [ ] Cartes sur secteur de préférence (un changement de batterie décale les niveaux).

## 2. Allumage

- [ ] Allumer le point d'accès, puis S, puis les 4 récepteurs — **personne dans la zone pendant 5 s après chaque allumage**.
- [ ] PC sur le Wi-Fi `WISEE_CSI` (pas d'internet sur ce réseau ; mot de passe : voir `firmware/README_UDP.md`).
- [ ] Fermer tout autre programme qui écoute les cartes (viewer, record_multi, autre dashboard).

## 3. Calibration guidée puis page soignants

Depuis `acquisition\python` :

```
powershell -ExecutionPolicy Bypass -File .\seance_video.ps1
```

1. Test de réception 20 s : vérifier **≈ 90 trames/s sur les 4 RX** (sinon `r` pour refaire, voir dépannage).
2. Salle vide 60 s : tout le monde hors de la zone. **À partir d'ici : ne plus toucher au montage, ne redémarrer aucune carte.**
3. 4 passages guidés (ordres 1 à 4, ≈ 5 min 30 chacun) : la personne suit la voix, 15 s immobile par case.
   (`-Passages 2` pour gagner 11 min : jamais essayé, moins sûr.)
4. Salle vide 60 s.
5. La page soignants s'ouvre (http://127.0.0.1:8766) après ≈ 30 s d'entraînement de la localisation.

En cas de redémarrage d'une carte après l'étape 2 : tout refaire depuis l'étape 2.

## 4. Vérification avant de filmer (2 min)

- [ ] Ouvrir http://127.0.0.1:8766/technique dans un autre onglet : 4 RX à ≈ 90 trames/s, pas de message « RSSI à plus de 3 dB ».
- [ ] La personne se met immobile 15 s sur 3 cases éloignées (ex. A1, D4, B3) : la case affichée doit être juste ou voisine.
  Si c'est faux partout : refaire un passage guidé (le script peut être relancé, `s` pour sauter les étapes déjà faites).
- [ ] Revenir sur l'onglet de la page soignants **sans la recharger**.

## 5. Tournage (≈ 10 min)

Filmer en même temps la pièce (téléphone, la personne et les repères au sol visibles) **et** l'écran
(enregistrement d'écran : Win + Alt + R avec la Xbox Game Bar, ou OBS).

| N° | La personne | On doit voir |
|---|---|---|
| 1 | Hors de la zone 30 s | « Chambre vide », grille éteinte |
| 2 | Entre et marche 30 s | « Actif », case verte qui suit |
| 3 | Immobile 15 s sur 4 cases (ex. A1, A4, D4, D1), puis 2 cases du centre | « Immobile », case bleue, journal « Immobile en … » |
| 4 | S'assoit au sol / s'allonge lentement | état affiché ; une alerte peut se déclencher (geste piège) |
| 5 | Chute sur le matelas, reste au sol | bandeau rouge « Chute possible » ; cliquer « Vu, je m'en occupe » |
| 6 | Se relève et sort | « Actif » puis « Chambre vide » ; frise et journal complets |

- **Ne pas recharger la page** pendant le tournage (frise et journal repartent de zéro).
- Le CSI et le journal sont enregistrés dans `acquisition/data/DIRECT_<date>/dashboard_<heure>/`.
- Plusieurs prises possibles : arrêter (Ctrl+C) et relancer seulement le dashboard, sans recalibrer :
  `venv\Scripts\python.exe -m skeleton.dashboard_direct --soins --enregistrer --loc-campagne CLASSE_<date>_video --seuil-chute 0.20` (depuis la racine du dépôt).

## 6. À dire honnêtement dans la vidéo / au jury

- Démonstration sur un seul sujet, dans la salle où les modèles ont été calibrés le jour même.
- Alerte chute : 3 chutes sur 6 détectées sur une prise jamais vue, 3 fausses alertes en 7,5 min (seuil 0,20 choisi après ce test) : ce qui se passe dans la vidéo n'est pas un taux.
- **Vidéos de personnes : jamais sur git.**

## Dépannage rapide

| Symptôme | Que faire |
|---|---|
| 0 trame d'un RX | PC sur `WISEE_CSI` ? autre programme ouvert ? carte alimentée ? |
| Un RX à 9–45 trames/s | rapprocher le point d'accès, vérifier l'alimentation, redémarrer CETTE carte puis refaire la calibration |
| Case fausse partout | carte redémarrée ou déplacée → salle vide + passage guidé |
| « Capteurs non joignables » sur la page | le dashboard s'est arrêté : le relancer (commande ci-dessus) |
