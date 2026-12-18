#ifndef __LS_WIFI_TYPE_H_
#define __LS_WIFI_TYPE_H_

#pragma once

#include <stdbool.h>
#include "ls_err.h"

#ifndef CFG_STA_MAX
#define CFG_STA_MAX (4)
#endif

#ifndef CFG_VIF_MAX
#define CFG_VIF_MAX (1)
#endif

#define MAX_AP_SCAN (50)

#ifndef __PACKED
#define __PACKED __attribute__ ((__packed__))
#endif

/// Interface index
typedef enum
{
    /// DEFAULT interface index
    WIFI_VIF_DEFAULT_IDX = 0,
    /// SNIFFER interface index
    WIFI_VIF_SNIFFER_IDX = 0,
    /// STA interface index
    WIFI_VIF_STA_IDX = 0,
#if CFG_VIF_MAX > 1
    /// AP interface index
    WIFI_VIF_AP_IDX,
#else
    WIFI_VIF_AP_IDX = WIFI_VIF_STA_IDX,
#endif
} wifi_vif_idx_e;

/// wifi interface mode
typedef enum
{
    WIFI_MODE_NULL = 0,    /**< null mode */
    WIFI_MODE_STA,         /**< WiFi station mode */
    WIFI_MODE_AP,          /**< WiFi soft-AP mode */
    WIFI_MODE_SNIFFER,     /**< WiFi sniffer mode */
} wifi_mode_e;

/// WiFi Channel Band
enum wifi_band
{
    WIFI_BAND_2G4,   /** 2.4GHz Band */
    WIFI_BAND_5G,    /** 5GHz band */
    WIFI_BAND_MAX,   /** Number of bands */
};

/// WiFi Channel Bandwidth
typedef enum
{
    /// 20MHz BW
    WIFI_BW_20,
    /// 40MHz BW
    WIFI_BW_40,
    /// 80MHz BW
    WIFI_BW_80,
    /// 160MHz BW
    WIFI_BW_160,
    /// 80+80MHz BW
    WIFI_BW_80P80,
    /// Reserved BW
    WIFI_BW_OTHER,
} wifi_bandwidth_e;

typedef enum
{
    WIFI_SEC_AUTO = 0,              /**< WiFi automatically detect the security type */
    WIFI_SEC_OPEN,                  /**< Open system. */
    WIFI_SEC_WEP,                   /**< WEP security, **it's unsafe security, please don't use it** */
    WIFI_SEC_WPA_PSK,               /**< WPA TKIP/AES security */
    WIFI_SEC_WPA2_PSK,              /**< WPA2 AES */
    WIFI_SEC_WPA_PSK_WPA2_PSK,      /**< WPA or WPA2 mixed */
    WIFI_SEC_WPA_ENTERPRISE,        /**< WPA Enterprise */
    WIFI_SEC_WPA3_SAE,              /**< WPA3 SAE */
    WIFI_SEC_WPA2_PSK_WPA3_SAE,     /**< WPA3 SAE or WPA2 AES */
    WIFI_SEC_UNKNOWN = 0xFF,
} wifi_security_e;

// wifi error reason code, 1-99 is reserved for spec definations
#define WIFI_ERROR_STA_AUTH_FAIL               100
#define WIFI_ERROR_STA_ASSOC_FAIL              101
#define WIFI_ERROR_STA_CONNECT_NO_TARGET_AP    102
#define WIFI_ERROR_STA_LINK_LOSS               103

/**************************/
/// wifi event id define
typedef enum
{
    EVENT_WIFI_INIT_DONE = 1,
    EVENT_WIFI_CONNECTED,
    EVENT_WIFI_DISCONNECT,
    EVENT_WIFI_GOT_IP,
    EVENT_WIFI_SCAN_DONE,
    EVENT_WIFI_AP_STARTED,
    EVENT_WIFI_AP_STOPPED,
    EVENT_WIFI_AP_STA_ADD,
    EVENT_WIFI_AP_STA_DEL,

    EVENT_WIFI_SNIFFER_STARTED,
    EVENT_WIFI_SNIFFER_STOPPED,

    // error event
    EVENT_WIFI_STA_CONNECT_FAIL,
    EVENT_WIFI_STA_DHCP_FAIL,

    EVENT_WIFI_MAX = 63,
} wifi_event_id_e;

/// NVDS ID
typedef enum
{
    NVDS_TAG_WIFI_MIN = 0,
    NVDS_TAG_WIFI_AT_STA_SSID,
    NVDS_TAG_WIFI_AT_STA_PWD,
    NVDS_TAG_WIFI_AT_STA_AUTOCONN,

    NVDS_TAG_WIFI_MAX = 255,
} wifi_nvds_tag_e;

// parameters for EVENT_WIFI_AP_STA_ADD report
typedef struct
{
    uint8_t sta_idx;  //peer sta_idx which is connected, use to get sta info by wifi_ap_get_sta_info
} event_ap_sta_add_param_t;

// parameters for EVENT_WIFI_AP_STA_DEL report,  use to get sta info by wifi_ap_get_sta_info
typedef struct
{
    uint8_t sta_idx;  //peer sta_idx which is disconnected
} event_ap_sta_del_param_t;

// parameters for EVENT_WIFI_CONNECT_FAIL report,  use to get connect fail reason code
typedef struct
{
    uint32_t reason_code;
} event_connect_fail_param_t;

// parameters for EVENT_WIFI_DISCONNECT report,  use to get disconnect reason code
typedef struct
{
    uint32_t reason_code;
} event_disconnect_param_t;

/**************************/

#ifndef MAC_ADDR_LEN
/// MAC address length in bytes.
#define MAC_ADDR_LEN 6
#endif

#define MAX_CHANNELS_NUM (14)

/// SSID maximum length.
#define WIFI_SSID_LEN 32

/// password maximum length.
#define WIFI_PASSWORD_LEN 64

/// SSID.
typedef struct wifi_ssid
{
    /// Actual length of the SSID.
    uint8_t length;
    /// Array containing the SSID name.
    uint8_t array[WIFI_SSID_LEN + 1];
} wifi_ssid_t;

///
typedef struct wifi_link_status
{
    /**
    * connected success or not. (Set to 0 if interface is not connected)
    */
    uint8_t is_connected;
    /**
     * BSSID of the AP. (Set to 0 if interface is not connected)
     */
    uint8_t bssid[MAC_ADDR_LEN];
    /**
     * RSSI (in dBm) of the last received beacon. (valid only if connected)
     */
    int8_t rssi;
    /**
     * noise (in dBm), detected in the last beacon duration. (valid only if connected)
     */
    int8_t noise;
    /**
     * SSID of the AP (valid only if connected)
     */
    char ssid[WIFI_SSID_LEN + 1];
    /**
     * channel number of the AP (valid only if connected)
     */
    int8_t channel;
    /**
     * AID of the STA (valid only if connected)
     */
    uint16_t aid;
} wifi_link_status_t;

typedef struct wifi_sniffer_frame_info
{
    /**
     * Interface index that received the frame. (-1 if unknown)
     */
    int fvif_idx;
    /**
     * Length (in bytes) of the frame.
     */
    uint16_t length;
    /**
     * Primary channel frequency (in MHz) on which the frame has been received.
     */
    uint16_t freq;
    /**
     * Received signal strength (in dBm)
     */
    int8_t rssi;
    /**
     * Frame payload. Can be NULL if sniffer mode is started with @p uf parameter set to
     * true. In this case all other fields are still valid.
     */
    uint8_t *payload;
} wifi_sniffer_frame_info_t;

typedef void (*wifi_sniffer_rx_cb)(wifi_sniffer_frame_info_t *info, void *cb_arg);

typedef struct sniffer_para
{
    /// interface index
    uint8_t itf_idx;
    /// Channel bandwidth (@ref wifi_bandwidth_e)
    uint8_t bw;
    /// Frequency for Primary 20MHz channel (in MHz)
    uint16_t prim20_freq;
    /// Frequency center of the contiguous channel or center of Primary 80+80 (in MHz)
    uint16_t center1_freq;
    /// Frequency center of the contiguous channel of Secondary 80+80 (in MHz)
    uint16_t center2_freq;
    /// Frame received callback.
    wifi_sniffer_rx_cb cb;
    /// Parameter for the sniffer callback
    void *cb_arg;
} wifi_sniffer_para_t;

typedef enum
{
    DHCP_CLIENT = 0,
    //use static ipv4 address
    STATIC_IPV4,
} wifi_dhcp_mode_e;

typedef struct wifi_connect_cfg
{
    /**
     * SSID to connect to (mandatory)
     */
    uint8_t ssid[WIFI_SSID_LEN + 1];
    /**
     * dhcp mode (mandatory)
     */
    wifi_dhcp_mode_e dhcp_mode;
    /**
     * AP password/PSK passed as a string (i.e. MUST be terminated by a null byte)
     */
    uint8_t key[WIFI_PASSWORD_LEN + 1];
    /**
     * AP BSSID. Optional, clear it to 0 if not set.
     */
    uint8_t bssid[MAC_ADDR_LEN];
    /**
     * AP frequency. Optional, you can specify up to two frequencies on which AP
     * will be scanned. This is to speed up connection and should be set 0 if no used.
     */
    uint16_t freq[2];
    /**
     * security mode, suggest to choose auto (WIFI_SEC_AUTO)
     */
    wifi_security_e sec;
    /**
     * config static ip when set dhcp_mode to STATIC_IPV4
     * not use when set dhcp_mode to DHCP_CLIENT
     */
    char ip4_ip[16];    //e.g. "192.168.1.100"
    char ip4_mask[16];  //e.g. "255.255.255.0"
    char ip4_gw[16];    //e.g. "192.168.1.1"
} wifi_connect_cfg_t;


/// scan params
typedef struct wifi_scan_params
{
    uint8_t ssid_len;
    uint8_t ssid_array[WIFI_SSID_LEN];
    uint8_t bssid[MAC_ADDR_LEN];
    uint8_t bssid_set_flag;
    uint8_t channel_cnt;
    /**
     * channel 1~ 14
     * channel[0] = 10  scan channel 10
    */
    uint8_t channel[MAX_CHANNELS_NUM];
} wifi_scan_params_t;

typedef struct wifi_scan_result
{
    uint32_t mode;
    uint32_t last_timestamp;
    uint8_t ssid_len;
    char ssid[WIFI_SSID_LEN + 1];
    uint8_t bssid[MAC_ADDR_LEN];
    uint8_t channel;
    int8_t rssi;
    uint8_t auth;
    uint8_t cipher;
    uint8_t wps;
    uint8_t is_used;
} wifi_scan_result_t;

typedef struct wifi_sta_basic_info
{
    uint8_t  sta_idx;
    uint8_t  is_used;
    uint8_t  sta_mac[MAC_ADDR_LEN];
    uint16_t aid;
    char     ip[16]; //e.g. "192.168.1.100"
} wifi_sta_basic_info_t;

/// ap start params
typedef struct wifi_ap_cfg_params
{
    /// must be set
    uint8_t ssid[WIFI_SSID_LEN + 1];;
    /// AP password/PSK passed as a string (i.e. MUST be terminated by a null byte)
    uint8_t pwd[WIFI_PASSWORD_LEN + 1];;
    /// OPEN/WPA/WPA2 can be supported
    /// if WIFI_SECURITY_AUTO is setted, will be OPEN mode when pwd is NULL or WPA2 mode when pwd exists
    wifi_security_e sec;
    /// if zero, the default value 6 will be setted
    uint8_t channel;
    /// Channel bandwidth (@ref wifi_bandwidth_e)
    uint8_t bw;
    ///ap_max_inactivity - Timeout in seconds to detect STA's inactivity
    ///This timeout value is used in AP mode to clean up inactive stations.
    uint32_t ap_max_inactivity;
} wifi_ap_cfg_params_t;

typedef struct wifi_connect_ind_stat_info
{
    uint16_t status_code;
    uint16_t reason_code;
    char ssid[WIFI_SSID_LEN + 1];
    char pwd[WIFI_PASSWORD_LEN + 1];
    /// BSSID
    uint8_t bssid[MAC_ADDR_LEN];
    /// band 2.4G or 5G
    uint8_t chan_band;
    /// channel
    uint8_t channel;
    /// Association Id allocated by the AP for this connection
    uint16_t aid;
    /// Index of the VIF for which the association process is complete
    uint8_t vif_idx;
    /// Index of the STA entry allocated for the AP
    uint8_t ap_sta_idx;
    /// Index of the LMAC channel context the connection is attached to
    uint8_t ch_idx;
    /// Flag indicating if the AP is supporting QoS
    bool qos;
    /// Flags indicating which BSS capabilities are valid (HT/VHT/QoS/HE/etc.)
    uint32_t capa_flags;
} wifi_connect_ind_stat_info_t;

typedef struct wifi_conf
{
    char country_code[3];
    int channel_nums;
} wifi_conf_t;

typedef struct wifi_ap_info
{
    uint8_t ssid[WIFI_SSID_LEN + 1];         /**< SSID of the Wi-Fi network. */
    uint8_t bssid[MAC_ADDR_LEN];         /**< BSSID of the Wi-Fi network. */
    uint8_t security;         /**< Wi-Fi Security. */
    uint8_t pwd[WIFI_PASSWORD_LEN + 1];          /**< WPA/WPA2 passphrase. */
    uint8_t channel;          /**< Channel number. */
} wifi_ap_info_t;

/// Power Save mode setting
typedef enum
{
    /// Power-save off
    WIFI_PS_MODE_OFF,
    /// Power-save on - Normal mode
    WIFI_PS_MODE_ON,
    /// Power-save on - Dynamic mode
    WIFI_PS_MODE_ON_DYN,
} ps_mode_type_e;

/**
 * @brief Wi-Fi 80211 frame TX control.
 */
typedef struct wifi_80211_tx_info
{
    uint8_t* pkt;                   /**< 80211 data tx packet address */
    int      len;                   /**< 80211 data tx packet length */
    uint8_t  wifi_vif_idx;          /**refer to wifi_vif_idx_e, indicate wifi mode index*/
} wifi_80211_tx_info_t;

/**
  * @brief WiFi PHY rate encodings
  *
  */
typedef enum
{
    WIFI_PHY_RATE_1M_L      = 0x00, /**< 1 Mbps with long preamble */
    WIFI_PHY_RATE_2M_L      = 0x01, /**< 2 Mbps with long preamble */
    WIFI_PHY_RATE_5M_L      = 0x02, /**< 5.5 Mbps with long preamble */
    WIFI_PHY_RATE_11M_L     = 0x03, /**< 11 Mbps with long preamble */
    WIFI_PHY_RATE_2M_S      = 0x05, /**< 2 Mbps with short preamble */
    WIFI_PHY_RATE_5M_S      = 0x06, /**< 5.5 Mbps with short preamble */
    WIFI_PHY_RATE_11M_S     = 0x07, /**< 11 Mbps with short preamble */

    WIFI_PHY_RATE_6M        = 0x10, /**< 6 Mbps */
    WIFI_PHY_RATE_9M        = 0x11, /**< 9 Mbps */
    WIFI_PHY_RATE_12M       = 0x12, /**< 12 Mbps */
    WIFI_PHY_RATE_18M       = 0x13, /**< 18 Mbps */
    WIFI_PHY_RATE_24M       = 0x14, /**< 24 Mbps */
    WIFI_PHY_RATE_36M       = 0x15, /**< 36 Mbps */
    WIFI_PHY_RATE_48M       = 0x16, /**< 48 Mbps */
    WIFI_PHY_RATE_54M       = 0x17, /**< 54 Mbps */
    /**< rate table and guard interval information for each MCS rate*/
    /*
     -----------------------------------------------------------------------------------------------------------
            MCS RATE             |          HT20           |          HT40           |          HE20           |
     WIFI_PHY_RATE_MCS0_LGI      |     6.5 Mbps (800ns)    |    13.5 Mbps (800ns)    |     8.1 Mbps (1600ns)   |
     WIFI_PHY_RATE_MCS1_LGI      |      13 Mbps (800ns)    |      27 Mbps (800ns)    |    16.3 Mbps (1600ns)   |
     WIFI_PHY_RATE_MCS2_LGI      |    19.5 Mbps (800ns)    |    40.5 Mbps (800ns)    |    24.4 Mbps (1600ns)   |
     WIFI_PHY_RATE_MCS3_LGI      |      26 Mbps (800ns)    |      54 Mbps (800ns)    |    32.5 Mbps (1600ns)   |
     WIFI_PHY_RATE_MCS4_LGI      |      39 Mbps (800ns)    |      81 Mbps (800ns)    |    48.8 Mbps (1600ns)   |
     WIFI_PHY_RATE_MCS5_LGI      |      52 Mbps (800ns)    |     108 Mbps (800ns)    |      65 Mbps (1600ns)   |
     WIFI_PHY_RATE_MCS6_LGI      |    58.5 Mbps (800ns)    |   121.5 Mbps (800ns)    |    73.1 Mbps (1600ns)   |
     WIFI_PHY_RATE_MCS7_LGI      |      65 Mbps (800ns)    |     135 Mbps (800ns)    |    81.3 Mbps (1600ns)   |
     WIFI_PHY_RATE_MCS8_LGI      |          -----          |          -----          |    97.5 Mbps (1600ns)   |
     WIFI_PHY_RATE_MCS9_LGI      |          -----          |          -----          |   108.3 Mbps (1600ns)   |
     -----------------------------------------------------------------------------------------------------------
    */
    WIFI_PHY_RATE_MCS0_LGI  = 0x20, /**< MCS0 with long GI */
    WIFI_PHY_RATE_MCS1_LGI  = 0x21, /**< MCS1 with long GI */
    WIFI_PHY_RATE_MCS2_LGI  = 0x22, /**< MCS2 with long GI */
    WIFI_PHY_RATE_MCS3_LGI  = 0x23, /**< MCS3 with long GI */
    WIFI_PHY_RATE_MCS4_LGI  = 0x24, /**< MCS4 with long GI */
    WIFI_PHY_RATE_MCS5_LGI  = 0x25, /**< MCS5 with long GI */
    WIFI_PHY_RATE_MCS6_LGI  = 0x26, /**< MCS6 with long GI */
    WIFI_PHY_RATE_MCS7_LGI  = 0x27, /**< MCS7 with long GI */
    WIFI_PHY_RATE_MCS8_LGI  = 0x28, /**< MCS8 with long GI for WIFI6 */
    WIFI_PHY_RATE_MCS9_LGI  = 0x29, /**< MCS9 with long GI for WIFI6 */
    /*
     -----------------------------------------------------------------------------------------------------------
            MCS RATE             |          HT20           |          HT40           |          HE20           |
     WIFI_PHY_RATE_MCS0_SGI      |     7.2 Mbps (400ns)    |      15 Mbps (400ns)    |      8.6 Mbps (800ns)   |
     WIFI_PHY_RATE_MCS1_SGI      |    14.4 Mbps (400ns)    |      30 Mbps (400ns)    |     17.2 Mbps (800ns)   |
     WIFI_PHY_RATE_MCS2_SGI      |    21.7 Mbps (400ns)    |      45 Mbps (400ns)    |     25.8 Mbps (800ns)   |
     WIFI_PHY_RATE_MCS3_SGI      |    28.9 Mbps (400ns)    |      60 Mbps (400ns)    |     34.4 Mbps (800ns)   |
     WIFI_PHY_RATE_MCS4_SGI      |    43.3 Mbps (400ns)    |      90 Mbps (400ns)    |     51.6 Mbps (800ns)   |
     WIFI_PHY_RATE_MCS5_SGI      |    57.8 Mbps (400ns)    |     120 Mbps (400ns)    |     68.8 Mbps (800ns)   |
     WIFI_PHY_RATE_MCS6_SGI      |      65 Mbps (400ns)    |     135 Mbps (400ns)    |     77.4 Mbps (800ns)   |
     WIFI_PHY_RATE_MCS7_SGI      |    72.2 Mbps (400ns)    |     150 Mbps (400ns)    |       86 Mbps (800ns)   |
     WIFI_PHY_RATE_MCS8_SGI      |          -----          |          -----          |    103.2 Mbps (800ns)   |
     WIFI_PHY_RATE_MCS9_SGI      |          -----          |          -----          |    114.7 Mbps (800ns)   |
     -----------------------------------------------------------------------------------------------------------
    */
    WIFI_PHY_RATE_MCS0_SGI  = 0x30, /**< MCS0 with short GI */
    WIFI_PHY_RATE_MCS1_SGI  = 0x31, /**< MCS1 with short GI */
    WIFI_PHY_RATE_MCS2_SGI  = 0x32, /**< MCS2 with short GI */
    WIFI_PHY_RATE_MCS3_SGI  = 0x33, /**< MCS3 with short GI */
    WIFI_PHY_RATE_MCS4_SGI  = 0x34, /**< MCS4 with short GI */
    WIFI_PHY_RATE_MCS5_SGI  = 0x35, /**< MCS5 with short GI */
    WIFI_PHY_RATE_MCS6_SGI  = 0x36, /**< MCS6 with short GI */
    WIFI_PHY_RATE_MCS7_SGI  = 0x37, /**< MCS7 with short GI */
    WIFI_PHY_RATE_MCS8_SGI  = 0x38, /**< MCS8 with short GI for WIFI6*/
    WIFI_PHY_RATE_MCS9_SGI  = 0x39, /**< MCS9 with short GI for WIFI6*/
    /*
     -----------------------------------------------------------------------------------------------------------
       WIFI6 3.2us MCS RATE         |               HE20            |
     WIFI_PHY_RATE_MCS0_3D2SGI      |           7.3 Mbps (3200ns)   |
     WIFI_PHY_RATE_MCS1_3D2SGI      |          14.6 Mbps (3200ns)   |
     WIFI_PHY_RATE_MCS2_3D2SGI      |          21.9 Mbps (3200ns)   |
     WIFI_PHY_RATE_MCS3_3D2SGI      |          29.3 Mbps (3200ns)   |
     WIFI_PHY_RATE_MCS4_3D2SGI      |          43.9 Mbps (3200ns)   |
     WIFI_PHY_RATE_MCS5_3D2SGI      |          58.5 Mbps (3200ns)   |
     WIFI_PHY_RATE_MCS6_3D2SGI      |          65.8 Mbps (3200ns)   |
     WIFI_PHY_RATE_MCS7_3D2SGI      |          73.1 Mbps (3200ns)   |
     WIFI_PHY_RATE_MCS8_3D2SGI      |          87.8 Mbps (3200ns)   |
     WIFI_PHY_RATE_MCS9_3D2SGI      |          97.5 Mbps (3200ns)   |
     -----------------------------------------------------------------------------------------------------------
    */

    WIFI_PHY_RATE_MCS0_3D2GI  = 0x40, /**< MCS0 with short GI */
    WIFI_PHY_RATE_MCS1_3D2GI  = 0x41, /**< MCS1 with short GI */
    WIFI_PHY_RATE_MCS2_3D2GI  = 0x42, /**< MCS2 with short GI */
    WIFI_PHY_RATE_MCS3_3D2GI  = 0x43, /**< MCS3 with short GI */
    WIFI_PHY_RATE_MCS4_3D2GI  = 0x44, /**< MCS4 with short GI */
    WIFI_PHY_RATE_MCS5_3D2GI  = 0x45, /**< MCS5 with short GI */
    WIFI_PHY_RATE_MCS6_3D2GI  = 0x46, /**< MCS6 with short GI */
    WIFI_PHY_RATE_MCS7_3D2GI  = 0x47, /**< MCS7 with short GI */
    WIFI_PHY_RATE_MCS8_3D2GI  = 0x48, /**< MCS8 with short GI */
    WIFI_PHY_RATE_MCS9_3D2GI  = 0x49, /**< MCS9 with short GI */

    WIFI_PHY_RATE_AUTO = 0xff,               /** auto rate */
    WIFI_PHY_RATE_MAX,
} wifi_phy_rate_e;

typedef struct pwr_table
{
    int8_t     pwr_11b[4];
    int8_t     pwr_11g[8];
    int8_t     pwr_11n_ht20[8];
    int8_t     pwr_11ax_he20[10];
#ifdef CFG_5G
    int8_t     pwr_11ac_vht20[10];
    int8_t     pwr_11n_ht40[8];
    int8_t     pwr_11ac_vht40[10];
    int8_t     pwr_11ax_he40[10];
#endif
} pwr_table_t;

typedef enum
{
    CHAN_ALL = 0,  /** all channel type */
    LOW_CHAN = 1,  /** low channel type */
    MID_CHAN = 2,  /** mid channel type */
    HIGH_CHAN = 3  /** high channel type */
} chan_type_e;


struct wifi_mac_hdr
{
    uint16_t fctl;
    uint16_t durid;
    uint8_t addr1[MAC_ADDR_LEN];
    uint8_t addr2[MAC_ADDR_LEN];
    uint8_t addr3[MAC_ADDR_LEN];
    uint16_t seq;
} __PACKED;

#endif
