# Méthodologie de la campagne de mesures
## Localisation · détection de chute · squelette · respiration et rythme cardiaque

Objectif de la campagne : obtenir des données **avec vérité terrain** pour entraîner et surtout **évaluer honnêtement**
ce que nos 4 ESP32-S3 permettent réellement. Chaque objectif a une mesure de référence, un protocole,
et un critère de réussite **fixé avant** de mesurer.

---

## 1. Point de départ : ce que permettent les données actuelles

| Objectif | Avec le DATASET du 10/11 | Pourquoi | Ce qui manque |
|---|---|---|---|
| Localisation | **impossible à entraîner ou à évaluer** | aucune position enregistrée ; test L2/L3 du 14/10 non concluant | position de la personne à chaque instant |
| Détection de chute | possible et évaluée (50/50 chutes, 0 fausse alerte sur montages) | — | vraies transitions enregistrées d'un trait, gestes qui ressemblent à une chute, autre lieu |
| Squelette | **seulement paramétrique** (piloté par l'activité) | aucune position d'articulation enregistrée | position des articulations à chaque instant (caméra) |
| Respiration | non évaluée | pas de mesure de référence | rythme respiratoire de référence |
| Rythme cardiaque | non évalué | pas de mesure de référence | rythme cardiaque de référence |

Ce qui est en simulation (`skeleton/results/faisabilite*.json`, `localisation_sim.json`) n'est qu'une **indication** : seules
les mesures ci-dessous permettront de conclure.

---

## 2. Prérequis communs (à valider AVANT chaque séance)

**Acquisition**
- Pertes **< 5 %** et **≥ 80 trames/s** sur chaque récepteur, vérifiées sur 2 minutes (bilan de `skeleton.session`).
  Pistes si ce n'est pas le cas : liaison série USB (testée à 2 Mbauds le 14/10 : 1,5 % de pertes), format UDP binaire compact,
  point d'accès sur un autre canal que la mesure.
- **Garder les `.txt` bruts** (HT-LTF 40 MHz, 128 sous-porteuses, numéro de trame de l'émetteur) : les copier sur un disque après chaque séance.
- Un **seul PC** enregistre tout (CSI, webcam, consignes) : une seule horloge.

**Montage figé et documenté**
- Position (x, y, z) de chaque carte au mètre ruban, orientation des antennes, photo + schéma coté. Cartes **fixées au scotch** ;
  rien ne bouge pendant toute la campagne. Si on bouge, c'est un nouveau « montage », noté comme tel.
- L'opérateur au PC reste **toujours au même endroit**, hors de la zone, noté sur le schéma.

**Sécurité et éthique**
- Chutes **uniquement sur un matelas épais** (gym ou matelas de lit), personne en bonne santé, arrêt à la moindre gêne.
- Vidéo de personnes : **accord écrit** de chaque participant, vidéos gardées en local (jamais publiées, pas sur git),
  utilisées uniquement pour étiqueter les données. Le système final reste sans caméra.

---

## 3. Montage de la zone de mesure

Dans un vrai logement, **les pièces n'ont pas toutes la même taille** : le montage s'adapte à la pièce, il n'est pas figé.
Exemple pour une zone de L × l mètres (ici 5 × 4 m) :

```
        RX4 (h=1,5 m) ●──────────────────── L ────────────────────● RX3 (h=0,5 m)
                      │  A4     B4     C4     D4     E4           │
                      │  A3     B3     C3     D3     E3           l     webcam en hauteur
                      │  A2     B2     C2     D2     E2           │     dans un coin (voit
                      │  A1     B1     C1     D1     E1           │     toute la grille)
        RX1 (h=0,5 m) ●─────────────────────────────────────────● RX2 (h=1,5 m)
                         émetteur S + AP : au centre (h=1 m) ou au milieu d'un bord
```

- **Zone utile** = la partie de la pièce où l'on veut surveiller la personne (pas forcément toute la pièce : on exclut
  par exemple l'intérieur d'un placard ou le dessous d'un lit). Les 4 récepteurs sont aux **coins de cette zone**, au plus près des murs.
- **Repère commun à toutes les pièces** : origine = RX1, axe x vers RX2, axe y vers RX4. Toutes les positions (cartes, personne)
  sont notées en mètres dans ce repère, et la taille de la pièce et de la zone dans `montage.json`.
- **Grille au sol au scotch, cases de 1 m** couvrant la zone : colonnes A, B, C… (axe x), rangées 1, 2, 3… (axe y).
  Une pièce de 3 × 3 m a 9 cases, une de 5 × 4 m en a 20. La grille sert seulement à guider la personne et à vérifier la webcam ;
  **la vraie référence est la position (x, y) mesurée par la webcam**, qui ne dépend pas de la taille de la grille.
- Récepteurs **à des hauteurs différentes** (alternance 0,5 m / 1,5 m) : donne de l'information sur la hauteur du corps.
- **Portée** : le montage a fonctionné dans la salle de classe (récepteurs à 9 × 7 m, DATASET du 10/11). Au-delà, ou pour
  une pièce en L, à vérifier à la séance pilote (trames/s et pertes à chaque récepteur). Si une pièce est trop grande,
  on la découpe en **zones** surveillées chacune par son propre groupe de cartes.
- Option firmware à décider après la séance pilote : toutes les cartes émettent à tour de rôle (liens qui se croisent).

### 3.1 Pièces de tailles différentes : ce que ça change

| Objectif | Effet de la pièce | Ce qu'on fait |
|---|---|---|
| Activité, chute | le signal change (murs, meubles, distances) mais le mouvement reste visible | données dans **plusieurs pièces** ; test sur une **pièce jamais vue** ; adaptation courte (`finetune.py`) si besoin |
| Respiration | dépend surtout de la **distance aux liens** émetteur-récepteur | mesurer la distance maximale (bloc « distance aux liens » du §5.4) |
| Localisation | une empreinte de signal est **propre à une pièce** : elle ne se transfère pas telle quelle | deux voies à comparer pendant la campagne (ci-dessous) |

Pour la localisation, deux voies :
1. **Calibration à l'installation** : dans chaque nouvelle pièce, 2 à 3 min de calibration. La personne se tient 15 s
   sur 5 points connus (4 coins de la zone + centre), puis fait un tour de la zone en marchant. Le modèle est ajusté sur ces points.
   C'est ce que font la plupart des systèmes Wi-Fi du commerce.
2. **Méthode géométrique, sans calibration** : on donne au modèle les **positions des récepteurs** (mesurées au mètre ruban)
   et des grandeurs qui dépendent peu de la pièce (quels liens émetteur-récepteur sont perturbés, et de combien).
   La position est estimée à partir de la géométrie des liens, et le résultat est exprimé dans le repère commun.

La campagne mesure les deux sur une **pièce jamais vue** : sans calibration, puis avec 1 min, puis avec 3 min.
On saura ainsi combien de calibration il faut, au lieu de le supposer.

---

## 4. Mesures de référence (vérité terrain)

| Objectif | Référence | Matériel | Coût |
|---|---|---|---|
| Localisation | case de la grille (consigne) + **position (x, y) des pieds** par webcam | webcam USB fixe en hauteur, grille calibrée (4 coins connus) | ~30 € |
| Chute | consigne + **instant exact** sur la vidéo | même webcam, matelas | — |
| Squelette | **17 points COCO** extraits de la vidéo (YOLOv8-pose ou MediaPipe), 3D approximative possible | même webcam (une 2e webcam de côté si possible) | ~30 € |
| Respiration | **accéléromètre d'un téléphone posé sur le thorax** (appli d'enregistrement de capteurs, ex. phyphox) + respiration au **métronome** | téléphone, métronome | 0 € |
| Rythme cardiaque | **oxymètre de pouls** ou ceinture cardio (relevé continu si possible) | oxymètre ~20 € / ceinture ~60 € | 20–60 € |

**Synchronisation** : au début de chaque session, **clap visible** (vidéo) + **3 tapes sur le téléphone** (pic dans l'accéléromètre),
au moment annoncé par le script. Tous les fichiers sont recalés sur cet instant.

---

## 5. Protocoles par objectif

Chaque session commence et finit par **60 s de pièce vide** (référence et mesure de la dérive).
Les consignes sont annoncées par `skeleton.session` (texte + bip), dans un **ordre aléatoire** quand c'est possible.

### 5.1 Localisation (≈ 30 min par personne)

| Bloc | Contenu | Durée |
|---|---|---|
| Calibration | le protocole de calibration du §3.1 (5 points × 15 s + un tour en marchant), **toujours en premier** | 2–3 min |
| Statique | **16 cases tirées au hasard** (toutes si la pièce en a moins), dans un ordre aléatoire : debout 15 s, puis assis 15 s (chaise déplacée avec la personne) | ≤ 16 × 30 s = 8 min |
| Statique, répétition | même chose, autre tirage | 8 min |
| Trajets | marche le long de chaque rangée, de chaque colonne et des 2 diagonales, 2 allers-retours chacun | 5–10 min selon la pièce |
| Marche libre | déplacements naturels dans la zone (vidéo = vérité) | 3 min |

Le nombre de cases tirées est plafonné pour que la durée ne dépende pas de la taille de la pièce.

### 5.2 Détection de chute (≈ 25 min par personne)

| Bloc | Contenu | Répétitions |
|---|---|---|
| Chutes | sur matelas, **vers l'avant, l'arrière, le côté**, depuis : debout immobile, en marchant, juste après s'être levé d'une chaise. Chaque chute suivie de 10 s au sol puis se relever | ≥ 10 chutes / personne |
| **Faux amis** (ne sont PAS des chutes) | s'asseoir brusquement, se baisser ramasser un objet, s'allonger volontairement et lentement, s'accroupir, sauter, laisser tomber un sac lourd sur le matelas | 3 × chaque geste |
| Activité normale longue | 10 min de vie normale dans la zone (marcher, s'asseoir, se lever, téléphoner...) | 1 fois |

L'activité normale longue sert à mesurer le **nombre de fausses alertes par heure**, le critère qui compte en pratique.

### 5.3 Squelette (≈ 20 min par personne, avec vidéo obligatoire)

| Bloc | Contenu |
|---|---|
| Gestes des bras | lever / baisser un bras puis l'autre, les deux, bras tendus devant, sur les côtés (5 × chaque) |
| Gestes du tronc | se pencher en avant, sur les côtés, tourner le buste, s'accroupir, se relever |
| Postures | debout, assis, à genoux, allongé (dos / ventre / côté), 20 s chacune |
| Enchaînements | marcher → s'asseoir → se lever → marcher, en continu |
| Orientation | refaire les gestes des bras face à RX1, puis face à RX3 |

Ces mouvements sont **continus et variés** : c'est ce qui manquait au DATASET (5 postures figées seulement).

### 5.4 Respiration et rythme cardiaque (≈ 25 min par personne)

| Bloc | Contenu | Durée |
|---|---|---|
| Respiration guidée | assis immobile, respiration au métronome à **6, 10, 15, 20, 25 resp/min** | 5 × 90 s |
| Respiration libre | assis, puis debout, puis allongé, respiration naturelle | 3 × 90 s |
| Apnée | 15 s d'apnée au milieu d'une minute immobile | 3 fois |
| Distance aux liens | respiration à 15 resp/min sur une ligne émetteur-récepteur, puis à 1 m, puis à 2 m | 3 × 90 s |
| Cardiaque | assis très immobile 2 min (oxymètre au doigt), puis **30 flexions**, puis de nouveau 2 min assis (rythme qui varie de ~60 à ~110 bpm) | ~6 min |

**Attente honnête** : la respiration d'une personne immobile est plausible. Le rythme cardiaque avec 4 ESP32 mono-antenne
est **peu probable**. Ce protocole permet de le **démontrer dans un sens ou dans l'autre**, chiffres à l'appui.

### 5.5 En complément (si le temps le permet)
- **Comptage** : 1, 2, 3 puis 4 personnes sur des cases connues, immobiles puis en marche (3 × 2 min chaque).
- **À travers le mur** : récepteurs derrière une cloison, pièce vide / personne immobile / personne qui marche (3 × 2 min).

---

## 6. Organisation des séances

1. **Séance pilote (≈ 1 h 30, 1 personne)** : prérequis du §2, puis 4 quadrants (localisation), 5 chutes + 5 faux amis,
   10 min de gestes, 3 respirations au métronome. → Analyse (§8) **avant** de lancer la suite : le signal porte-t-il l'information ?
2. **Campagne (≈ 3 séances de 2 h)** : **3 à 5 personnes**, **au moins 2 jours différents** (porte, meubles tels qu'ils sont ce jour-là),
   et **au moins 3 pièces de tailles différentes**, par exemple une chambre (~3 × 3 m), un séjour (~5 × 4 m) et la salle de classe.
   Les logements des membres du groupe suffisent. La pièce de test doit être **réservée dès le départ** : on n'y regarde
   aucun résultat avant l'évaluation finale.
3. **Rôles** pendant une séance : un **opérateur** (PC, vérifie les trames/s), un **sujet**, un **observateur** qui remplit la fiche.

**Fiche de séance** (une par session) : date, heure, lieu, montage (photo), personne (taille, vêtements), porte ouverte/fermée,
personnes présentes hors zone, incidents (carte redémarrée, consigne mal suivie à t = …, chute ratée…).

---

## 7. Rangement des données

```
acquisition/data/CAMPAGNE_<date>/
├── <piece>/montage.json      par pièce : taille de la pièce et de la zone utile, positions (x, y, z) des cartes
│                             dans le repère commun (origine RX1), orientation, schéma, photo
├── index.csv                 une ligne par session : objectif, personne, jour, durée, trames/s, qualité
└── <objectif>/<personne>/session_AAAAMMJJ_HHMMSS/
        RX1..RX4.csv          format DATASET (versionné)
        RX1..RX4.txt          bruts (NON versionnés, sauvegardés sur disque)
        consignes.json        étiquettes (segments début/fin/état/case)
        predictions.csv       sortie du modèle en direct
        video.mp4             (local, non versionné)
        reference_*.csv       accéléromètre / oxymètre, recalés sur le clap
        fiche.txt             fiche de séance
```

---

## 8. Analyse et critères de décision (fixés avant de mesurer)

**Règle d'évaluation** : on entraîne sans une personne (ou sans un jour, ou **sans une pièce**) et on teste sur elle (ou sur lui).
Jamais de test sur la même séance que l'entraînement. Le résultat qui compte pour un vrai logement est celui sur la
**pièce jamais vue**. Les critères ci-dessous sont des propositions, à valider avec l'encadrant.

**Localisation dans des pièces de tailles différentes** : une erreur de 1 m n'a pas le même sens dans 3 × 3 m et dans 9 × 7 m.
On donne donc toujours l'erreur en mètres **et** rapportée à la taille de la zone, à côté de la référence « toujours au centre »
calculée pour la même pièce. Les quadrants (4 quarts de la zone) restent comparables d'une pièce à l'autre.

| Objectif | Métrique | Référence de comparaison | Réussi si | Sinon |
|---|---|---|---|---|
| Localisation | % de quadrants justes, % de cases justes, erreur médiane (m et % de la diagonale de la zone), immobile et en mouvement séparés ; sans calibration / 1 min / 3 min | « toujours au centre » de la même pièce ; hasard (25 % pour les quadrants, 1 / nombre de cases) | quadrants ≥ 80 % sur une **pièce non vue**, avec au plus 3 min de calibration | zone probable + confiance, ou montage à liens croisés, ou limite démontrée |
| Chute | sensibilité (% de chutes détectées), fausses alertes par heure d'activité normale, délai | — | ≥ 90 % des chutes, ≤ 1 fausse alerte / h | réglage des seuils, plus de « faux amis » à l'entraînement |
| Squelette | erreur moyenne par articulation (mm, 2D ou 3D), PCK, sur une personne non vue | **squelette type de l'activité** (ce qu'on a aujourd'hui) | au moins 20 % meilleur que la référence | squelette paramétrique conservé, limite démontrée |
| Respiration | erreur absolue (resp/min) sur fenêtres de 30 s, sujet immobile | référence accéléromètre | erreur médiane ≤ 2 resp/min sur ≥ 80 % des fenêtres | limite démontrée (préciser la distance maximale) |
| Rythme cardiaque | erreur absolue (bpm) sur fenêtres de 30 s | oxymètre | ≤ 5 bpm sur ≥ 70 % des fenêtres | limite démontrée |

---

## 9. Outils

| Existe déjà | À préparer avant la campagne |
|---|---|
| `skeleton.session` : consignes guidées + enregistrement + modèle en direct | protocole « grille » (cases en ordre aléatoire, trajets, blocs pièce vide) |
| `skeleton.finetune` : adaptation à un nouveau lieu | enregistrement webcam synchronisé + calibration de la grille |
| `skeleton.viewer` : visualisation et test en direct | extraction des 17 points (YOLOv8-pose / MediaPipe) et de la position des pieds |
| `csi_preprocess_breathing.py` : filtrage respiration | import et recalage des références (téléphone, oxymètre) |
| | scripts d'analyse qui appliquent le §8 et sortent le verdict |

---

## 10. Risques

| Risque | Conséquence | Parade |
|---|---|---|
| Pertes Wi-Fi élevées (comme le 10/11) | données inutilisables | prérequis du §2 vérifié à chaque séance ; série USB |
| Carte déplacée ou redémarrée | empreintes faussées | cartes scotchées, montage photographié, noter dans la fiche |
| Sujet qui ne suit pas la consigne | étiquettes fausses | observateur + vidéo ; marquer l'instant dans la fiche |
| Trop peu de personnes / de jours | résultats trop optimistes | minimum 3 personnes et 2 jours |
| Une seule pièce mesurée | aucune idée du comportement chez quelqu'un d'autre | minimum 3 pièces de tailles différentes, dont une réservée au test |
| Pièce trop grande pour 4 cartes | trames perdues, zones aveugles | vérifier à la séance pilote ; découper en zones |
| Blessure pendant les chutes | — | matelas épais, chutes contrôlées, arrêt immédiat en cas de gêne |
