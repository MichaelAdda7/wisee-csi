#include <string.h>
#include "wisee_paquet.h"

size_t wse_ecrire_paquet(uint8_t *out, size_t cap, uint8_t rx_id, const wse_trame_t *trames, uint8_t n)
{
    size_t taille = WSE_TAILLE_ENTETE + (size_t)n * sizeof(wse_trame_t);
    if (n < 1 || n > WSE_TRAMES_PAR_PAQUET || cap < taille) {
        return 0;
    }
    memcpy(out, "WSE1", 4);
    out[4] = WSE_VERSION;
    out[5] = rx_id;
    out[6] = n;
    out[7] = 0;
    memcpy(out + WSE_TAILLE_ENTETE, trames, (size_t)n * sizeof(wse_trame_t));
    return taille;
}

bool wse_doit_envoyer(uint8_t n_en_attente, uint32_t age_ms)
{
    return n_en_attente >= WSE_TRAMES_PAR_PAQUET || (n_en_attente > 0 && age_ms >= WSE_DELAI_MAX_MS);
}
