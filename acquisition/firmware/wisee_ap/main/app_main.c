/*
 * WISEE - point d'acces Wi-Fi (carte de secours ESP32-S3)
 *
 * Reseau local du systeme : SSID WISEE_CSI, canal 11, 40 MHz (HT40, canal secondaire en dessous),
 * soit exactement le canal de l'emetteur csi_send. Les recepteurs (csi_recv_udp) s'y connectent
 * avec une IP fixe 192.168.4.201 a .204, le PC s'y connecte en DHCP (192.168.4.2 a .101).
 * Le point d'acces est 192.168.4.1.
 */

#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "nvs_flash.h"
#include "esp_mac.h"
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_netif.h"
#include "esp_event.h"
#include "esp_system.h"

#define WISEE_SSID       "WISEE_CSI"
#define WISEE_PASSWORD   "A_DEFINIR"        /* 8 caracteres minimum (WPA2) ; identique aux RX */
#define WISEE_CHANNEL    11
#define MAX_STATIONS     6                      /* 4 recepteurs + PC + 1 PC (tableau de bord) */

static const char *TAG = "wisee_ap";

/* MAC d'usine des recepteurs (relevees le 09/12/2026) : pour nommer les appareils dans le journal */
static const struct { uint8_t mac[6]; const char *nom; } RX_CONNUS[] = {
    {{0xa4, 0xcb, 0x8f, 0xd5, 0xa7, 0x74}, "RX1"},
    {{0xa4, 0xcb, 0x8f, 0xd5, 0x35, 0xb4}, "RX2"},
    {{0xa4, 0xcb, 0x8f, 0xd4, 0xaf, 0xd8}, "RX3"},
    {{0xa4, 0xcb, 0x8f, 0xd5, 0x4a, 0x10}, "RX4"},
};

static const char *nom_appareil(const uint8_t *mac)
{
    for (size_t i = 0; i < sizeof(RX_CONNUS) / sizeof(RX_CONNUS[0]); i++) {
        if (memcmp(mac, RX_CONNUS[i].mac, 6) == 0) {
            return RX_CONNUS[i].nom;
        }
    }
    return "autre (PC ?)";
}

static void event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (id == WIFI_EVENT_AP_STACONNECTED) {
        wifi_event_ap_staconnected_t *e = (wifi_event_ap_staconnected_t *)data;
        ESP_LOGI(TAG, "Appareil connecte : " MACSTR " %s (AID %d)", MAC2STR(e->mac), nom_appareil(e->mac), e->aid);
    } else if (id == WIFI_EVENT_AP_STADISCONNECTED) {
        wifi_event_ap_stadisconnected_t *e = (wifi_event_ap_stadisconnected_t *)data;
        ESP_LOGW(TAG, "Appareil deconnecte : " MACSTR " %s (AID %d, raison %d)", MAC2STR(e->mac),
                 nom_appareil(e->mac), e->aid, e->reason);
    }
}

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);
    ESP_LOGI(TAG, "Demarrage (raison %d : 1 = mise sous tension, 3 = logiciel, 4-7 = plantage, 9 = brownout, 14 = coupure alimentation)",
             (int)esp_reset_reason());

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_ap();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &event_handler, NULL));

    wifi_config_t ap = {0};
    strcpy((char *)ap.ap.ssid, WISEE_SSID);
    ap.ap.ssid_len = strlen(WISEE_SSID);
    strcpy((char *)ap.ap.password, WISEE_PASSWORD);
    ap.ap.channel = WISEE_CHANNEL;
    ap.ap.authmode = WIFI_AUTH_WPA2_PSK;
    ap.ap.max_connection = MAX_STATIONS;
    ap.ap.pmf_cfg.required = false;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
    /* (09/12) esp_wifi_set_protocol(11G|11N) refuse par ESP-IDF 5.5 (ESP_ERR_INVALID_ARG) : on garde b/g/n par defaut */
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_AP, WIFI_BW_HT40));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    /* canal 11 en 40 MHz : le canal secondaire ne peut etre qu'en dessous (11-) */
    esp_err_t ch_err = esp_wifi_set_channel(WISEE_CHANNEL, WIFI_SECOND_CHAN_BELOW);
    ESP_LOGI(TAG, "esp_wifi_set_channel(11, dessous) -> %s", esp_err_to_name(ch_err));

    uint8_t primary;
    wifi_second_chan_t second;
    wifi_bandwidth_t bw;
    esp_wifi_get_channel(&primary, &second);
    esp_wifi_get_bandwidth(WIFI_IF_AP, &bw);
    ESP_LOGI(TAG, "Point d'acces %s pret : canal %d, secondaire %s, %s, IP 192.168.4.1",
             WISEE_SSID, primary,
             second == WIFI_SECOND_CHAN_BELOW ? "en dessous" : (second == WIFI_SECOND_CHAN_ABOVE ? "au dessus" : "aucun"),
             bw == WIFI_BW_HT40 ? "40 MHz" : "20 MHz");

    while (1) {
        wifi_sta_list_t list;
        esp_wifi_get_channel(&primary, &second);
        esp_wifi_get_bandwidth(WIFI_IF_AP, &bw);
        if (esp_wifi_ap_get_sta_list(&list) == ESP_OK) {
            ESP_LOGI(TAG, "%d appareil(s) connecte(s) | canal %d, secondaire %s, %s", list.num, primary,
                     second == WIFI_SECOND_CHAN_BELOW ? "en dessous" : (second == WIFI_SECOND_CHAN_ABOVE ? "au dessus" : "aucun"),
                     bw == WIFI_BW_HT40 ? "40 MHz" : "20 MHz");
            for (int i = 0; i < list.num; i++) {
                ESP_LOGI(TAG, "   " MACSTR "  %-12s  RSSI %d dBm", MAC2STR(list.sta[i].mac),
                         nom_appareil(list.sta[i].mac), list.sta[i].rssi);
            }
        }
        vTaskDelay(pdMS_TO_TICKS(10000));
    }
}
