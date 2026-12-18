#include "errno_gcp.h"
#include "gcl_heap.h"
#include "ic_message.h"
#include "thinker_gcl.h"
#include "thinker_ipc.h"

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include <zephyr/sys/util.h>

LOG_MODULE_REGISTER(thinker_gcl, CONFIG_THINKER_GCL_LOG_LEVEL);

enum thinker_gcl_state {
	THINKER_GCL_STATE_UNINIT = 0,
	THINKER_GCL_STATE_INIT,
	THINKER_GCL_STATE_PREPARE,
	THINKER_GCL_STATE_START,
	THINKER_GCL_STATE_STOP,
	THINKER_GCL_STATE_RESET = THINKER_GCL_STATE_INIT,
};

struct thinker_gcl_handle {
	enum thinker_gcl_state state;

	gcl_cb_list_t event_callbacks;
};

static struct thinker_gcl_handle thinker_handle = {
	.state = THINKER_GCL_STATE_UNINIT,
};

int thinker_gcl_init(void)
{
	int ret;

	if (thinker_handle.state != THINKER_GCL_STATE_UNINIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	thinker_handle.state = THINKER_GCL_STATE_INIT;
	thinker_handle.event_callbacks = gcl_cb_list_create();
	thinker_ipc_init(thinker_handle.event_callbacks);

	WAIT_FOR(ic_message_remote_is_connected(IC_MESSAGE_ID_THINKER), 2000000, NULL);

	ret = thinker_ipc_comp_create();
	if (ret) {
		LOG_ERR("thinker_ipc_comp_create failed, ret=%d", ret);
		return ret;
	}

	return 0;
}

int thinker_gcl_deinit(void)
{
	if (thinker_handle.state != THINKER_GCL_STATE_INIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	thinker_ipc_deinit();

	gcl_cb_list_delete(thinker_handle.event_callbacks);
	thinker_handle.state = THINKER_GCL_STATE_UNINIT;
	thinker_handle.event_callbacks = NULL;

	return 0;
}

int thinker_gcl_prepare(void)
{
	int ret;

	if (thinker_handle.state != THINKER_GCL_STATE_INIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = thinker_ipc_comp_prepare();
	if (ret) {
		return ret;
	}

	thinker_handle.state = THINKER_GCL_STATE_PREPARE;

	return 0;
}

int thinker_gcl_reset(void)
{
	int ret;

	if (thinker_handle.state < THINKER_GCL_STATE_PREPARE) {
		return -GCL_ERR_INVALID_STATE;
	}

	if (thinker_handle.state == THINKER_GCL_STATE_START) {
		ret = thinker_gcl_engine_stop();
		if (ret) {
			return ret;
		}
		thinker_handle.state = THINKER_GCL_STATE_STOP;
	}

	if (thinker_handle.state == THINKER_GCL_STATE_STOP) {
		ret = thinker_ipc_comp_reset();
		if (ret) {
			return ret;
		}
		thinker_handle.state = THINKER_GCL_STATE_RESET;
	}

	thinker_handle.state = THINKER_GCL_STATE_RESET;

	return 0;
}

int thinker_gcl_engine_start(void)
{
	int ret;

	if (thinker_handle.state < THINKER_GCL_STATE_PREPARE) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = thinker_ipc_comp_start();
	if (ret) {
		return ret;
	}

	thinker_handle.state = THINKER_GCL_STATE_START;

	return 0;
}

int thinker_gcl_engine_stop(void)
{
	int ret;

	if (thinker_handle.state < THINKER_GCL_STATE_START) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = thinker_ipc_comp_stop();
	if (ret) {
		return ret;
	}

	thinker_handle.state = THINKER_GCL_STATE_STOP;

	return 0;
}

int thinker_gcl_model_load(const void *model, uint32_t model_size)
{
	int ret;
	thinker_ipc_control_t *control;

	if (thinker_handle.state != THINKER_GCL_STATE_INIT &&
	    thinker_handle.state != THINKER_GCL_STATE_STOP) {
		return -GCL_ERR_INVALID_STATE;
	}

	control = (thinker_ipc_control_t *)gcl_heap_caps_malloc(
		sizeof(thinker_ipc_control_t) + sizeof(uint32_t) * 2,
		GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
	control->control = THINKER_CONTROL_MODEL_LOAD;
	control->len = sizeof(uint32_t) * 2;

	memcpy(&control->data[sizeof(uint32_t) * 0], &model, sizeof(uint32_t));
	memcpy(&control->data[sizeof(uint32_t) * 1], &model_size, sizeof(uint32_t));

	ret = thinker_ipc_comp_control(control);

	gcl_heap_free(control);

	return ret;
}

int thinker_gcl_model_unload(void)
{
	int ret;
	thinker_ipc_control_t *control;

	if (thinker_handle.state != THINKER_GCL_STATE_INIT &&
	    thinker_handle.state != THINKER_GCL_STATE_STOP) {
		return -GCL_ERR_INVALID_STATE;
	}

	control = (thinker_ipc_control_t *)gcl_heap_caps_malloc(
		sizeof(thinker_ipc_control_t), GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
	control->control = THINKER_CONTROL_MODEL_UNLOAD;
	control->len = 0;

	ret = thinker_ipc_comp_control(control);

	gcl_heap_free(control);

	return ret;
}

int thinker_gcl_forward(const tData *inputs, uint32_t input_cnt, uint32_t flags)
{
	int ret;
	thinker_ipc_control_t *control;
	uint32_t control_len;
	uint8_t *control_data;

	if (thinker_handle.state != THINKER_GCL_STATE_START) {
		return -GCL_ERR_INVALID_STATE;
	}

	control_len = sizeof(input_cnt) + sizeof(*inputs) * input_cnt;
	if (flags) {
		control_len += sizeof(flags);
	}

	control = (thinker_ipc_control_t *)gcl_heap_caps_malloc(
		sizeof(thinker_ipc_control_t) + control_len,
		GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
	control->control = THINKER_CONTROL_FORWARD;
	control->len = control_len;

	control_data = &control->data[0];

	memcpy(control_data, &input_cnt, sizeof(uint32_t));
	control_data += sizeof(uint32_t);

	for (uint32_t i = 0; i < input_cnt; i++) {
		memcpy(control_data, &inputs[i], sizeof(tData));
		control_data += sizeof(tData);
	}

	if (flags) {
		memcpy(control_data, &flags, sizeof(uint32_t));
	}

	ret = thinker_ipc_comp_control(control);

	gcl_heap_free(control);

	return ret;
}

int thinker_gcl_add_callback(uint32_t events, thinker_cb_event_t cb, void *priv)
{
	if (thinker_handle.state != THINKER_GCL_STATE_INIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	if (cb == NULL) {
		return -GCL_ERR_INVALID_ARG;
	}

	return gcl_cb_list_add_callback(thinker_handle.event_callbacks, events, cb, priv);
}

int thinker_gcl_remove_callback(thinker_cb_event_t cb)
{
	if (thinker_handle.state != THINKER_GCL_STATE_INIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	if (cb == NULL) {
		return -GCL_ERR_INVALID_ARG;
	}

	if (thinker_handle.event_callbacks == NULL) {
		return -GCL_ERR_NOT_SUPPORTED;
	}

	return gcl_cb_list_remove_callback(thinker_handle.event_callbacks, cb);
}
