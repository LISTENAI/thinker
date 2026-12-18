#pragma once

#include "gcl_cb_list.h"
#include "ipc_comp.h"

#include <zephyr/types.h>

enum hsd_notify_event {
	HSD_NOFITY_RESULT,
};

int hsd_ipc_init(gcl_cb_list_t callbacks);
int hsd_ipc_deinit(void);
int hsd_ipc_comp_create(void);
int hsd_ipc_comp_destroy(void);
int hsd_ipc_comp_prepare(void);
int hsd_ipc_comp_reset(void);
int hsd_ipc_comp_start(void);
int hsd_ipc_comp_stop(void);
int hsd_ipc_comp_params_set(const ipc_comp_params_t *params);
int hsd_ipc_comp_stream_write(const uint8_t *data, size_t len);
