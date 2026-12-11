# Tournage de la vidéo de démonstration (grande salle, même montage que le 09/12 au soir), guidé.
# Lancer depuis acquisition\python :   powershell -ExecutionPolicy Bypass -File .\seance_video.ps1
# Mêmes réglages que le 09/12 fin d'après-midi (séance S_milieu_b) : salle vide + 4 passages guidés (ordres 1 à 4),
# LDA de Jérémy réentraîné sur ces passages, modèle de Maxime au seuil 0,20. Option : -Passages 2 pour gagner 11 min.
# Chaque étape attend Entrée (« s » + Entrée pour la sauter, « q » pour arrêter). Rien n'est effacé :
# une étape refaite crée une nouvelle prise (_002, _003...). NE PLUS TOUCHER au montage après l'étape 1.
param(
    [string]$Montage = "video",
    [string]$Sujet = "P1",
    [int]$Passages = 4
)
$ErrorActionPreference = "Stop"
$Py = "..\..\venv\Scripts\python.exe"
$Date = Get-Date -Format "yyyy-MM-dd"
$Commun = @("--montage", $Montage, "--racine", "..\data", "--date", $Date)

function Etape([string]$Titre, [string]$Consigne, [string[]]$Arguments) {
    Write-Host ""
    Write-Host ("=" * 78) -ForegroundColor Cyan
    Write-Host "  $Titre" -ForegroundColor Cyan
    Write-Host "  $Consigne"
    $r = Read-Host "  Entrée = lancer · s = sauter · q = arrêter"
    if ($r -eq "q") { exit 0 }
    if ($r -eq "s") { return }
    while ($true) {
        & $Py enregistrer_classe.py @Arguments @Commun --une-fois
        $r = Read-Host "  Entrée = étape suivante · r = refaire cette étape · q = arrêter"
        if ($r -eq "q") { exit 0 }
        if ($r -ne "r") { return }
    }
}

Write-Host "Tournage du $Date, montage « $Montage » -> ..\data\CLASSE_${Date}_$Montage" -ForegroundColor Green
Write-Host "Avant de commencer : chaque carte AU MÊME COIN qu'hier soir, S au centre à 0,80 m, RX à 0,75-0,80 m,"
Write-Host "PC sur le Wi-Fi WISEE_CSI, aucun autre programme qui écoute les cartes. Après chaque allumage : personne dans la zone 5 s."

Etape "0. Test de réception (20 s)" "Personne dans la zone. Vérifier ensuite ~90 trames/s sur les 4 RX." @("test")
Etape "1. Salle vide (60 s)" "Tout le monde HORS de la zone. À partir d'ici, ne plus toucher au montage ni redémarrer une carte." @("vide")
for ($k = 1; $k -le $Passages; $k++) {
    Etape "$($k + 1). Passage guidé, ordre $k (~5 min 30)" "$Sujet suit la voix : 15 s immobile sur chaque case." @("localisation", "--sujet", $Sujet, "--ordre", "$k")
}
Etape "$($Passages + 2). Salle vide (60 s)" "Tout le monde HORS de la zone." @("vide")

Write-Host ""
Write-Host "Calibration terminée. Lancement de la page soignants (entraînement de la localisation ~30 s)." -ForegroundColor Green
Write-Host "Page soignants : http://127.0.0.1:8766  ·  page technique (vérification) : http://127.0.0.1:8766/technique"
Write-Host "NE PAS recharger la page pendant le tournage (l'historique et le journal repartent de zéro)."
Push-Location ..\..
& .\venv\Scripts\python.exe -m skeleton.dashboard_direct --soins --enregistrer --loc-campagne "CLASSE_${Date}_$Montage" --seuil-chute 0.10 --confirmer-immobile 3
Pop-Location
