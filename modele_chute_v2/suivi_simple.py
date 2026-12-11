"""
Suivi SIMPLE : vide / immobile / mouvement + alerte chute (remplace suivi_posture.py en temps réel depuis le 09/12).

Pourquoi : « au sol » n'est pas mesurable avec ce montage (debout / assis / au sol : 40 %, hasard 33 %).
suivi_posture.py l'affichait après une chute jusqu'à un relevé, mais ce n'était qu'une mémoire de l'alerte,
et le relevé n'a jamais pu être vérifié. On n'affiche donc que ce que les modèles mesurent :
    état de la pièce (lissé)  vide · immobile (personne présente sans bouger) · mouvement
    alerte chute (P ≥ seuil)  -> « chute » affiché CHUTE_S secondes, puis retour à l'état de la pièce ;
                                 pas de 2e alerte pendant CHUTE_S (une même chute est vue sur plusieurs fenêtres)

Même interface que SuiviPosture : attribut .seuil, update(t, etat, p_chute) -> (affichage, événement ou None).
Auto-test : python suivi_simple.py
"""
CHUTE_S = 10.0


class SuiviSimple:
    def __init__(self, seuil, tick_s=0.5):
        self.seuil, self.tick_s, self.t_chute = seuil, tick_s, None

    def update(self, t, etat, p_chute):
        en_cours = self.t_chute is not None and t - self.t_chute < CHUTE_S
        if p_chute >= self.seuil and not en_cours:
            self.t_chute = t
            return "chute", "ALERTE CHUTE"
        return ("chute" if en_cours else etat), None


if __name__ == "__main__":
    s, got = SuiviSimple(0.3), []
    seq = [("immobile", 0.0)] * 2 + [("mouvement", 0.9)] + [("mouvement", 0.8)] * 3 + [("vide", 0.0)] * 20 \
        + [("immobile", 0.5)]
    for i, (e, p) in enumerate(seq):
        got.append(s.update(i * 0.5, e, p))
    aff = [g[0] for g in got]
    assert aff == ["immobile"] * 2 + ["chute"] * 20 + ["vide"] * 4 + ["chute"], aff
    assert [i for i, g in enumerate(got) if g[1]] == [2, 26], got
    print("auto-test OK")
