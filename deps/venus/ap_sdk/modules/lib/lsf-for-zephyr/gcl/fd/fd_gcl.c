#include "errno_gcp.h"
#include "fd_gcl.h"
#include "fd_ipc.h"
#include "gcl_heap.h"

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include <zephyr/sys/util.h>

#include <ic_message.h>

LOG_MODULE_REGISTER(fd_gcl, LOG_LEVEL_INF);

typedef enum {
	FD_GCL_STATE_UNINIT = 0,
	FD_GCL_STATE_INIT,
	FD_GCL_STATE_PREPARE,
	FD_GCL_STATE_START,
	FD_GCL_STATE_STOP,
	FD_GCL_STATE_RESET = FD_GCL_STATE_INIT,
} fd_gcl_state_e;

typedef struct {
	fd_gcl_state_e state;
	fd_gcl_params_t params;
	gcl_cb_list_t event_callbacks;
} fd_gcl_handle_t;

static fd_gcl_handle_t fd_handle = {
	.state = FD_GCL_STATE_UNINIT,
};

extern void dcache_clean_range(unsigned long start, unsigned long end);

int fd_gcl_init(void)
{
	int ret;

	if (fd_handle.state != FD_GCL_STATE_UNINIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	fd_handle.state = FD_GCL_STATE_INIT;
	fd_handle.event_callbacks = gcl_cb_list_create();
	fd_ipc_init(fd_handle.event_callbacks);

	WAIT_FOR(ic_message_remote_is_connected(IC_MESSAGE_ID_FD), 2000000, NULL);

	ret = fd_ipc_comp_create();
	if (ret) {
		LOG_ERR("fd_ipc_comp_create failed, ret:%d", ret);
		return ret;
	}

	/* Fill with default values */
	fd_handle.params.fd_face_detect_thres = 0.62f;
	fd_handle.params.fd_face_detect_pixesize = 11;
	fd_handle.params.fd_face_detect_probthres = 0.62f;
	fd_handle.params.fd_face_detect_nsmthres = 0.6f;
	fd_handle.params.fd_face_align_thres = 30.0f;
	fd_handle.params.fd_face_align_yawthres = 30.0f;
	fd_handle.params.fd_face_align_pitchthres = 30.0f;
	fd_handle.params.fd_face_align_rollthres = 30.0f;
	fd_handle.params.fd_face_verify_thres = 0.0f;
	fd_handle.params.fd_face_verify_regu_a = -12.8196f;
	fd_handle.params.fd_face_verify_regu_b = 10.3329f;
	fd_handle.params.fd_anti_spoofing_enlarge_scale = 0.2f;
	fd_handle.params.fd_anti_spoofing_thres = 0.65f;
	fd_handle.params.fd_face_transpose = 0;

	return 0;
}

int fd_gcl_deinit(void)
{
	if (fd_handle.state != FD_GCL_STATE_INIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	gcl_cb_list_delete(fd_handle.event_callbacks);
	fd_handle.state = FD_GCL_STATE_UNINIT;
	fd_handle.event_callbacks = NULL;

	return 0;
}

int fd_gcl_prepare(void)
{
	int ret;

	if (fd_handle.state != FD_GCL_STATE_INIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = fd_ipc_comp_prepare();
	if (ret) {
		return ret;
	}

	fd_handle.state = FD_GCL_STATE_PREPARE;

	return 0;
}

int fd_gcl_reset(void)
{
	int ret;

	if (fd_handle.state < FD_GCL_STATE_PREPARE) {
		return -GCL_ERR_INVALID_STATE;
	}

	if (fd_handle.state == FD_GCL_STATE_START) {
		ret = fd_gcl_engine_stop();
		if (ret) {
			return ret;
		}
		fd_handle.state = FD_GCL_STATE_STOP;
	}

	if (fd_handle.state == FD_GCL_STATE_STOP) {
		ret = fd_ipc_comp_reset();
		if (ret) {
			return ret;
		}
		fd_handle.state = FD_GCL_STATE_RESET;
	}

	fd_handle.state = FD_GCL_STATE_RESET;

	return 0;
}

static int fd_gcl_update_params(void)
{
	int ret;
	fd_ipc_params_t *params;

	params = (fd_ipc_params_t *)gcl_heap_caps_malloc(
		sizeof(fd_ipc_params_t) + sizeof(fd_gcl_params_t),
		GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
	params->flags = 0;
	params->len = sizeof(fd_gcl_params_t);
	memcpy(params->data, &fd_handle.params, sizeof(fd_gcl_params_t));

	ret = fd_ipc_comp_params_set(params);
	gcl_heap_free(params);
	if (ret) {
		return ret;
	}

	return 0;
}

int fd_gcl_engine_start(void)
{
	int ret;

	if (fd_handle.state < FD_GCL_STATE_PREPARE) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = fd_ipc_comp_start();
	if (ret) {
		return ret;
	}

	ret = fd_gcl_update_params();
	if (ret) {
		fd_gcl_reset();
		return -GCL_ERR_COMM_FAIL;
	}

	fd_handle.state = FD_GCL_STATE_START;

	return 0;
}

int fd_gcl_engine_stop(void)
{
	int ret;

	if (fd_handle.state < FD_GCL_STATE_START) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = fd_ipc_comp_stop();
	if (ret) {
		return ret;
	}

	fd_handle.state = FD_GCL_STATE_STOP;

	return 0;
}

int fd_gcl_params_set(const fd_gcl_params_t *params)
{
	memcpy(&fd_handle.params, params, sizeof(fd_gcl_params_t));

	if (fd_handle.state == FD_GCL_STATE_START) {
		return fd_gcl_update_params();
	}

	return 0;
}

int fd_gcl_params_get(fd_gcl_params_t *params)
{
	memcpy(params, &fd_handle.params, sizeof(fd_gcl_params_t));

	return 0;
}

int fd_gcl_stream_write(uint8_t *data, size_t len)
{
	int ret;
	uint8_t *ptr;

	if (fd_handle.state != FD_GCL_STATE_START) {
		return -GCL_ERR_INVALID_STATE;
	}

	if (!IS_IN_PSRAM_AP(data) || !IS_PTR_ALIGNED_BYTES(data, 32)) {
		ptr = gcl_heap_caps_malloc(len, GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
		memcpy(ptr, data, len);
	} else {
		ptr = data;
	}

	ret = fd_ipc_comp_stream_write(ptr, len);
	if (ptr != data) {
		gcl_heap_free(ptr);
	}

	return ret;
}

int fd_gcl_compare(const fd_gcl_feature_t *features, uint32_t features_cnt)
{
	int ret;
	fd_ipc_control_t *control;
	uint32_t control_len;
	uint8_t *control_data;
	uint32_t feature_addr;

	if (fd_handle.state != FD_GCL_STATE_START) {
		return -GCL_ERR_INVALID_STATE;
	}

	control_len = sizeof(uint32_t) + sizeof(fd_gcl_feature_t) * features_cnt;

	control = (fd_ipc_control_t *)gcl_heap_caps_malloc(sizeof(fd_ipc_control_t) + control_len,
							   GCL_HEAP_MALLOC_PSRAM |
								   GCL_HEAP_MALLOC_32BYTE);
	control->control = FD_CONTROL_COMPARE;
	control->len = control_len;

	control_data = &control->data[0];

	memcpy(control_data, &features_cnt, sizeof(features_cnt));
	control_data += sizeof(features_cnt);

	for (uint32_t i = 0; i < features_cnt; i++) {
		dcache_clean_range((uint32_t)features[i].feature,
				   (uint32_t)features[i].feature +
					   sizeof(float) * features[i].feature_dim);

		feature_addr = (uint32_t)AP2CP_ADDRESS((uint32_t)features[i].feature);
		memcpy(control_data, &feature_addr, sizeof(uint32_t));
		control_data += sizeof(uint32_t);

		memcpy(control_data, &features[i].feature_dim, sizeof(uint32_t));
		control_data += sizeof(uint32_t);
	}

	ret = fd_ipc_comp_control(control);
	gcl_heap_free(control);

	return ret;
}

int fd_gcl_add_callback(uint32_t events, fd_gcl_event_cb_t cb, void *priv)
{
	if (fd_handle.state != FD_GCL_STATE_INIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	if (cb == NULL) {
		return -GCL_ERR_INVALID_ARG;
	}

	return gcl_cb_list_add_callback(fd_handle.event_callbacks, events, cb, priv);
}

int fd_gcl_remove_callback(fd_gcl_event_cb_t cb)
{
	if (fd_handle.state != FD_GCL_STATE_INIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	if (cb == NULL) {
		return -GCL_ERR_INVALID_ARG;
	}

	if (fd_handle.event_callbacks == NULL) {
		return -GCL_ERR_NOT_SUPPORTED;
	}

	return gcl_cb_list_remove_callback(fd_handle.event_callbacks, cb);
}
