/*
 * WISEE - format binaire WSE1 des trames CSI (recepteur -> PC). Aucune dependance ESP-IDF :
 * teste sur PC par firmware/tests_hote/test_paquet.c. Decodeur PC : wisee_csi/binary.py.
 * Little-endian. Paquet = en-tete 8 o + n (1..5) trames de 288 o (max 1448 o, sous le MTU).
 */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define WSE_VERSION            1
#define WSE_N_VALEURS          128            /* LLTF : 64 sous-porteuses x (im, re), ordre ESP brut */
#define WSE_TRAMES_PAR_PAQUET  5
#define WSE_DELAI_MAX_MS       50             /* un lot incomplet part au bout de 50 ms */

typedef struct __attribute__((packed)) {
    uint32_t seq;                 /* compteur de l'emetteur S */
    uint32_t local_timestamp;     /* horloge de la carte, us */
    uint16_t sig_len;
    uint16_t len_orig;            /* info->len (384 en HT40) */
    int8_t   rssi;
    int8_t   noise_floor;
    uint8_t  rate, sig_mode, mcs, cwb, smoothing, not_sounding, aggregation, stbc,
             fec_coding, sgi, ampdu_cnt, channel, secondary_channel, ant, first_word_invalid, n_valeurs;
    uint8_t  reserve[2];
    int16_t  valeurs[WSE_N_VALEURS];
} wse_trame_t;

_Static_assert(sizeof(wse_trame_t) == 288, "wse_trame_t doit faire 288 octets");

#define WSE_TAILLE_ENTETE  8
#define WSE_TAILLE_MAX     (WSE_TAILLE_ENTETE + WSE_TRAMES_PAR_PAQUET * sizeof(wse_trame_t))

/* Ecrit le paquet dans out ; renvoie le nombre d'octets, 0 si n hors 1..5 ou cap trop petit. */
size_t wse_ecrire_paquet(uint8_t *out, size_t cap, uint8_t rx_id, const wse_trame_t *trames, uint8_t n);

/* Faut-il envoyer le lot ? (5 trames, ou au moins 1 trame qui attend depuis 50 ms) */
bool wse_doit_envoyer(uint8_t n_en_attente, uint32_t age_ms);
