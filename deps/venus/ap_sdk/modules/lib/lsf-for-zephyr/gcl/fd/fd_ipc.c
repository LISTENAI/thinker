#include "errno_gcp.h"
#include "fd_gcl.h"
#include "fd_ipc.h"

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>

#include <comm_service.h>
#include <gcl_heap.h>
#include <ic_message.h>

LOG_MODULE_REGISTER(fd_urpc, LOG_LEVEL_INF);

#define COMPONENT_FD_TYPE (1)
#define IPC_TIMOUT_MS	  (1000)

#define FD_STACK_SIZE CONFIG_FD_IPC_THREAD_STACK

extern void dcache_invalidate_range(unsigned long start, unsigned long end);
extern void dcache_clean_range(unsigned long start, unsigned long end);

struct fd_ipc_handle {
	int initialized;
	k_thread_stack_t *ipc_transfer_thread_stack;
	struct k_thread ipc_transfer_thread;
	gcl_cb_list_t callbacks;
};

struct fd_ipc_handle fd_ipc_handle = {
	.initialized = 0,
};

static K_SEM_DEFINE(ipc_reply_sem, 0, 1);
K_MSGQ_DEFINE(fd_ipc_send_msgq, sizeof(ipc_components_message_t), 10, 4);

static int fd_ipc_build_frame_send_async(uint8_t header, int comp_cmd, uint8_t flags, void *data,
					 uint16_t len);

static int32_t fd_ipc_wrap(ic_message_handle_info_t *handle_info, ic_message_msg_info_t *msg_info)
{
	uint32_t address;
	ipc_components_message_t *ipc_comp =
		(ipc_components_message_t *)&((uint8_t *)msg_info->msg)[0];

	if (fd_ipc_handle.callbacks == NULL) {
		return 0;
	}

	if (ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_REPLY) {
		k_sem_give(&ipc_reply_sem);
		return 0;
	} else if (ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_NOTIFY) {
		if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_STARTED) {
			gcl_cb_event_dispatch(fd_ipc_handle.callbacks, FD_CB_EVENT_STARTED, NULL,
					      0);
		} else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_STOPED) {
			gcl_cb_event_dispatch(fd_ipc_handle.callbacks, FD_CB_EVENT_STOPPED, NULL,
					      0);
		} else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_STREAM_EVENT) {
			gcl_cb_event_dispatch(fd_ipc_handle.callbacks, FD_CB_EVENT_STREAM, NULL, 0);
		} else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_RESULT) {
			address = CPAP_ADDRESS(ipc_comp->address);
			fd_ipc_notify_t *result = (fd_ipc_notify_t *)address;
			dcache_invalidate_range(address, address + ipc_comp->len);
			if (result->event == FD_NOTIFY_RESULT) {
				gcl_cb_event_dispatch(fd_ipc_handle.callbacks, FD_CB_EVENT_RESULT,
						      result->data, result->len);
			} else if (result->event == FD_NOTIFY_SCORE) {
				gcl_cb_event_dispatch(fd_ipc_handle.callbacks,
						      FD_CB_EVENT_COMPARE_SCORE, result->data,
						      result->len);
			}
		}

		if (ipc_comp->hdr.req_reply) {
			fd_ipc_build_frame_send_async(COMP_CONTEXT_IPC_GLB_REPLY,
						      ipc_comp->comp_cmd, 0, NULL, 0);
		}
	}

	return 0;
}

static int fd_ipc_frame_build(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len,
			      ipc_components_message_t *message)
{
	message->glb_cmd = header;
	message->comp_cmd = comp_cmd;
	message->comp_type = COMPONENT_FD_TYPE;
	message->req.flags = flags;
	message->len = len;
	message->address = (uint32_t)data;

	return 0;
}

static int fd_ipc_frame_send(ipc_components_message_t *message)
{
	int ret;

	if ((message->address != 0) && (message->len > 0)) {
		if (!IS_IN_FLASH_AP(message->address)) {
			dcache_clean_range((unsigned long)message->address,
					   (unsigned long)(message->address + message->len));
		}
	}

	message->address = AP2CP_ADDRESS((uint32_t)message->address);

	ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_FD, IC_MESSAGE_MSG_TYPE_CMD,
					(uint8_t *)message, sizeof(ipc_components_message_t));
	if (ret != URPC_SUCCESS) {
		LOG_ERR("ic_message_msg_send_by_id ret=%d", ret);
		return -GCL_ERR_TIMEOUT;
	}

	if ((message->hdr.cmd != COMP_CONTEXT_IPC_GLB_REPLY) && (message->hdr.req_reply)) {
		ret = k_sem_take(&ipc_reply_sem, K_MSEC(IPC_TIMOUT_MS));
		if (ret != 0) {
			LOG_ERR("wait reply for %02x:%02x timeout", message->glb_cmd,
				message->comp_cmd);
			return -GCL_ERR_TIMEOUT;
		}
	}

	return 0;
}

static void ipc_transfer_thread(void *, void *, void *)
{
	ipc_components_message_t message;

	while (1) {
		if (0 < k_msgq_get(&fd_ipc_send_msgq, &message, K_FOREVER)) {
			continue;
		}
		fd_ipc_frame_send(&message);
	}
}

static int fd_ipc_build_frame_send_sync(uint8_t header, int comp_cmd, uint8_t flags, void *data,
					uint16_t len)
{
	ipc_components_message_t message;

	fd_ipc_frame_build(header, comp_cmd, flags, data, len, &message);

	if (fd_ipc_frame_send(&message)) {
		return -GCL_ERR_TIMEOUT;
	}

	return 0;
}

static int fd_ipc_build_frame_send_async(uint8_t header, int comp_cmd, uint8_t flags, void *data,
					 uint16_t len)
{
	ipc_components_message_t message;

	if (fd_ipc_frame_build(header, comp_cmd, flags, data, len, &message)) {
		return -GCL_ERR_TIMEOUT;
	}

	if (k_msgq_put(&fd_ipc_send_msgq, &message, K_FOREVER)) {
		return GCL_ERR_INVALID_STATE;
	}

	return 0;
}

int fd_ipc_init(gcl_cb_list_t callbacks)
{
	int ret;

	fd_ipc_handle.callbacks = callbacks;

	if (fd_ipc_handle.initialized) {
		return 0;
	}

	ret = ic_message_register_by_id(IC_MESSAGE_ID_FD, fd_ipc_wrap, NULL);
	if (ret) {
		return ret;
	}

	fd_ipc_handle.ipc_transfer_thread_stack =
		gcl_heap_caps_malloc(FD_STACK_SIZE, GCL_HEAP_MALLOC_SRAM | GCL_HEAP_MALLOC_32BYTE);
	k_thread_create(&fd_ipc_handle.ipc_transfer_thread, fd_ipc_handle.ipc_transfer_thread_stack,
			FD_STACK_SIZE, ipc_transfer_thread, NULL, NULL, NULL, 1, 0, K_NO_WAIT);

	k_thread_name_set(&fd_ipc_handle.ipc_transfer_thread, "fd_ipc_transfer");
	fd_ipc_handle.initialized = 1;

	return 0;
}

int fd_ipc_deinit(void)
{
	fd_ipc_handle.callbacks = NULL;

	return 0;
}

int fd_ipc_comp_create(void)
{
	int ret;

	if ((ret = fd_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_NEW | IPC_HEADER_REQ_REPALY, 0,
						0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int fd_ipc_comp_destroy(void)
{
	int ret;

	if ((ret = fd_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_FREE | IPC_HEADER_REQ_REPALY,
						0, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int fd_ipc_comp_prepare(void)
{
	int ret;

	if ((ret = fd_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							IPC_HEADER_REQ_REPALY,
						COMP_IPC_CMD_PREPARE, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int fd_ipc_comp_reset(void)
{
	int ret;

	if ((ret = fd_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							IPC_HEADER_REQ_REPALY,
						COMP_IPC_CMD_RESET, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int fd_ipc_comp_start(void)
{
	int ret;

	if ((ret = fd_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							IPC_HEADER_REQ_REPALY,
						COMP_IPC_CMD_START, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int fd_ipc_comp_stop(void)
{
	int ret;

	if ((ret = fd_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							IPC_HEADER_REQ_REPALY,
						COMP_IPC_CMD_STOP, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int fd_ipc_comp_control(fd_ipc_control_t *control)
{
	int ret;

	if ((ret = fd_ipc_build_frame_send_sync(
		     COMP_CONTEXT_IPC_GLB_CONTROL | IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_CONTROL, 0,
		     control, sizeof(fd_ipc_control_t) + control->len)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int fd_ipc_comp_params_set(fd_ipc_params_t *params)
{
	int ret;

	if ((ret = fd_ipc_build_frame_send_sync(
		     COMP_CONTEXT_IPC_GLB_CONTROL | IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_PARAMS, 0,
		     params, sizeof(fd_ipc_params_t) + params->len)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int fd_ipc_comp_stream_write(uint8_t *data, size_t len)
{
	int ret;

	if ((ret = fd_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							IPC_HEADER_REQ_REPALY,
						COMP_IPC_CMD_STREAM_WR, 0, data, len)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}
