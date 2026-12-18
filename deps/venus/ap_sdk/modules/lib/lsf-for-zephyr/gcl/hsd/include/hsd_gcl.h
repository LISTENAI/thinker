#pragma once

#include <zephyr/sys/util_macro.h>
#include <zephyr/toolchain.h>
#include <zephyr/types.h>

#define HSD_CB_EVENT_STARTED BIT(0)
#define HSD_CB_EVENT_STOPPED BIT(1)
#define HSD_CB_EVENT_STREAM  BIT(2)
#define HSD_CB_EVENT_RESULT  BIT(3)

struct hsd_param {
	uint32_t key;
	float value;
};

typedef void (*hsd_gcl_event_cb_t)(uint32_t event, void *data, size_t len, void *priv);

int hsd_gcl_init(void);

int hsd_gcl_deinit(void);

int hsd_gcl_prepare(void);

int hsd_gcl_reset(void);

int hsd_gcl_engine_start(void);

int hsd_gcl_engine_stop(void);

int hsd_gcl_params_set(const struct hsd_param *params, uint32_t params_cnt);

int hsd_gcl_stream_write(const uint8_t *data, size_t len);

int hsd_gcl_add_callback(uint32_t events, hsd_gcl_event_cb_t cb, void *priv);

int hsd_gcl_remove_callback(hsd_gcl_event_cb_t cb);
