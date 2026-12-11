/* Test hote (gcc) de wisee_paquet.c : ecrit un paquet de 5 trames dans argv[1],
 * verifie wse_doit_envoyer. Lance par CSI_Prep_PFE/acquisition/python/tests/test_paquet_c.py */
#include <stdio.h>
#include <string.h>
#include "wisee_paquet.h"

int main(int argc, char **argv)
{
    if (argc < 2) return 2;
    wse_trame_t t[5];
    memset(t, 0, sizeof(t));
    for (int k = 0; k < 5; k++) {
        t[k].seq = k + 1; t[k].local_timestamp = 4294967000u; t[k].sig_len = 47; t[k].len_orig = 384;
        t[k].rssi = -55; t[k].noise_floor = -95; t[k].rate = 11; t[k].sig_mode = 1; t[k].mcs = 0; t[k].cwb = 1;
        t[k].smoothing = 1; t[k].not_sounding = 1; t[k].channel = 11; t[k].secondary_channel = 2;
        t[k].first_word_invalid = 1; t[k].n_valeurs = WSE_N_VALEURS;
        for (int i = 0; i < WSE_N_VALEURS; i++) t[k].valeurs[i] = (int16_t)(i - 64);
    }
    uint8_t buf[WSE_TAILLE_MAX];
    size_t n = wse_ecrire_paquet(buf, sizeof(buf), 3, t, 5);
    if (n != 1448) { fprintf(stderr, "taille %zu\n", n); return 1; }
    if (wse_ecrire_paquet(buf, sizeof(buf), 3, t, 0) != 0) return 1;
    if (wse_ecrire_paquet(buf, sizeof(buf), 3, t, 6) != 0) return 1;
    if (wse_ecrire_paquet(buf, 100, 3, t, 5) != 0) return 1;
    if (wse_doit_envoyer(0, 1000)) return 1;
    if (wse_doit_envoyer(1, 49)) return 1;
    if (!wse_doit_envoyer(1, 50)) return 1;
    if (!wse_doit_envoyer(5, 0)) return 1;
    FILE *f = fopen(argv[1], "wb");
    if (!f) return 1;
    fwrite(buf, 1, n, f);
    fclose(f);
    return 0;
}
