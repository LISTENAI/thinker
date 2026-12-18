#include "hsd_gcl.h"
#include "hsd_ipc.h"
#include "ic_message.h"
#include "ipc_comp.h"

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>

LOG_MODULE_REGISTER(hsd_ipc, CONFIG_HSD_GCL_LOG_LEVEL);

uint32_t ipc_comp_map_event(uint8_t cmd)
{
	if (cmd == COMP_IPC_CMD_NOTIFY_STARTED) {
		return HSD_CB_EVENT_STARTED;
	} else if (cmd == COMP_IPC_CMD_NOTIFY_STOPED) {
		return HSD_CB_EVENT_STOPPED;
	}

	return 0;
}

uint32_t ipc_comp_map_notify_event(uint32_t event)
{
	if (event == HSD_NOFITY_RESULT) {
		return HSD_CB_EVENT_RESULT;
	}

	return 0;
}

int hsd_ipc_init(gcl_cb_list_t callbacks)
{
	return ipc_comp_init(IC_MESSAGE_ID_HSD, callbacks);
}

int hsd_ipc_deinit(void)
{
	return ipc_comp_deinit();
}

int hsd_ipc_comp_create(void)
{
	int ret;

	if ((ret = ipc_comp_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_NEW | IPC_HEADER_REQ_REPALY,
						  0, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int hsd_ipc_comp_destroy(void)
{
	int ret;

	if ((ret = ipc_comp_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_FREE | IPC_HEADER_REQ_REPALY,
						  0, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int hsd_ipc_comp_prepare(void)
{
	int ret;

	if ((ret = ipc_comp_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							  IPC_HEADER_REQ_REPALY,
						  COMP_IPC_CMD_PREPARE, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int hsd_ipc_comp_reset(void)
{
	int ret;

	if ((ret = ipc_comp_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							  IPC_HEADER_REQ_REPALY,
						  COMP_IPC_CMD_RESET, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int hsd_ipc_comp_start(void)
{
	int ret;

	if ((ret = ipc_comp_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							  IPC_HEADER_REQ_REPALY,
						  COMP_IPC_CMD_START, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int hsd_ipc_comp_stop(void)
{
	int ret;

	if ((ret = ipc_comp_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							  IPC_HEADER_REQ_REPALY,
						  COMP_IPC_CMD_STOP, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int hsd_ipc_comp_params_set(const ipc_comp_params_t *params)
{
	int ret;

	if ((ret = ipc_comp_build_frame_send_sync(
		     COMP_CONTEXT_IPC_GLB_CONTROL | IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_PARAMS, 0,
		     params, sizeof(ipc_comp_params_t) + params->len)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int hsd_ipc_comp_stream_write(const uint8_t *data, size_t len)
{
	int ret;

	if ((ret = ipc_comp_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							  IPC_HEADER_REQ_REPALY,
						  COMP_IPC_CMD_STREAM_WR, 0, data, len)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}
