#include "errno_gcp.h"
#include "gcl_heap.h"
#include "hsd_gcl.h"
#include "hsd_ipc.h"
#include "hsd_utils.h"
#include "ic_message.h"

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include <zephyr/sys/util.h>

LOG_MODULE_REGISTER(hsd_gcl, CONFIG_HSD_GCL_LOG_LEVEL);

#define IC_MSG_TIMEOUT_US (2000000)

enum hsd_gcl_state {
	HSD_GCL_STATE_UNINIT = 0,
	HSD_GCL_STATE_INIT,
	HSD_GCL_STATE_PREPARE,
	HSD_GCL_STATE_START,
	HSD_GCL_STATE_STOP,
	HSD_GCL_STATE_RESET = HSD_GCL_STATE_INIT,
};

struct hsd_gcl_handle {
	enum hsd_gcl_state state;

	gcl_cb_list_t event_callbacks;
};

static struct hsd_gcl_handle hsd_handle = {
	.state = HSD_GCL_STATE_UNINIT,
};

int hsd_gcl_init(void)
{
	int ret;

	if (hsd_handle.state != HSD_GCL_STATE_UNINIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	hsd_handle.state = HSD_GCL_STATE_INIT;
	hsd_handle.event_callbacks = gcl_cb_list_create();
	hsd_ipc_init(hsd_handle.event_callbacks);

	WAIT_FOR(ic_message_remote_is_connected(IC_MESSAGE_ID_HSD), IC_MSG_TIMEOUT_US, NULL);

	ret = hsd_ipc_comp_create();
	if (ret) {
		LOG_ERR("hsd_ipc_comp_create failed, ret=%d", ret);
		return ret;
	}

	return 0;
}

int hsd_gcl_deinit(void)
{
	if (hsd_handle.state != HSD_GCL_STATE_INIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	hsd_ipc_deinit();

	gcl_cb_list_delete(hsd_handle.event_callbacks);
	hsd_handle.state = HSD_GCL_STATE_UNINIT;
	hsd_handle.event_callbacks = NULL;

	return 0;
}

int hsd_gcl_prepare(void)
{
	int ret;

	if (hsd_handle.state != HSD_GCL_STATE_INIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = hsd_ipc_comp_prepare();
	if (ret) {
		return ret;
	}

	hsd_handle.state = HSD_GCL_STATE_PREPARE;

	return 0;
}

int hsd_gcl_reset(void)
{
	int ret;

	if (hsd_handle.state < HSD_GCL_STATE_PREPARE) {
		return -GCL_ERR_INVALID_STATE;
	}

	if (hsd_handle.state == HSD_GCL_STATE_START) {
		ret = hsd_gcl_engine_stop();
		if (ret) {
			return ret;
		}
		hsd_handle.state = HSD_GCL_STATE_STOP;
	}

	if (hsd_handle.state == HSD_GCL_STATE_STOP) {
		ret = hsd_ipc_comp_reset();
		if (ret) {
			return ret;
		}
		hsd_handle.state = HSD_GCL_STATE_RESET;
	}

	hsd_handle.state = HSD_GCL_STATE_RESET;

	return 0;
}

int hsd_gcl_engine_start(void)
{
	int ret;

	if (hsd_handle.state < HSD_GCL_STATE_PREPARE) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = hsd_ipc_comp_start();
	if (ret) {
		return ret;
	}

	hsd_handle.state = HSD_GCL_STATE_START;

	return 0;
}

int hsd_gcl_engine_stop(void)
{
	int ret;

	if (hsd_handle.state < HSD_GCL_STATE_START) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = hsd_ipc_comp_stop();
	if (ret) {
		return ret;
	}

	hsd_handle.state = HSD_GCL_STATE_STOP;

	return 0;
}

int hsd_gcl_params_set(const struct hsd_param *params, uint32_t params_cnt)
{
	int ret;
	ipc_comp_params_t *ipc_params;

	uint32_t params_len = sizeof(params_cnt) + params_cnt * sizeof(params[0]);

	ipc_params = (ipc_comp_params_t *)gcl_heap_caps_malloc(
		sizeof(ipc_comp_params_t) + params_len,
		GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
	ipc_params->flags = 0;
	ipc_params->len = params_len;

	uint8_t *params_data = ipc_params->data;

	memcpy(params_data, &params_cnt, sizeof(params_cnt));
	params_data += sizeof(params_cnt);
	for (uint32_t i = 0; i < params_cnt; i++) {
		memcpy(params_data, &params[i], sizeof(params[i]));
		params_data += sizeof(params[i]);
	}

	ret = hsd_ipc_comp_params_set(ipc_params);
	gcl_heap_free(ipc_params);

	return ret;
}

int hsd_gcl_stream_write(const uint8_t *data, size_t len)
{
	int ret;
	uint8_t *ptr;

	if (hsd_handle.state != HSD_GCL_STATE_START) {
		return -GCL_ERR_INVALID_STATE;
	}

	if (!IS_IN_PSRAM_AP(data) || !IS_PTR_ALIGNED_BYTES(data, 32)) {
		ptr = gcl_heap_caps_malloc(len, GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
		memcpy(ptr, data, len);
	} else {
		ptr = (uint8_t *)data;
	}

	ret = hsd_ipc_comp_stream_write(ptr, len);
	if (ptr != data) {
		gcl_heap_free(ptr);
	}

	return ret;
}

int hsd_gcl_add_callback(uint32_t events, hsd_gcl_event_cb_t cb, void *priv)
{
	if (hsd_handle.state != HSD_GCL_STATE_INIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	if (cb == NULL) {
		return -GCL_ERR_INVALID_ARG;
	}

	return gcl_cb_list_add_callback(hsd_handle.event_callbacks, events, cb, priv);
}

int hsd_gcl_remove_callback(hsd_gcl_event_cb_t cb)
{
	if (hsd_handle.state != HSD_GCL_STATE_INIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	if (cb == NULL) {
		return -GCL_ERR_INVALID_ARG;
	}

	if (hsd_handle.event_callbacks == NULL) {
		return -GCL_ERR_NOT_SUPPORTED;
	}

	return gcl_cb_list_remove_callback(hsd_handle.event_callbacks, cb);
}
