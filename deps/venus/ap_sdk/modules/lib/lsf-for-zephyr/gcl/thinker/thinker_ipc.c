#include "comm_service.h"
#include "errno_gcp.h"
#include "gcl_heap.h"
#include "ic_message.h"
#include "ipc_ram.h"
#include "thinker_gcl.h"
#include "thinker_ipc.h"

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>

LOG_MODULE_REGISTER(thinker_ipc, CONFIG_THINKER_GCL_LOG_LEVEL);

#define COMPONENT_THINKER_TYPE (1)
#define IPC_TIMOUT_MS	       (1000)

extern void dcache_invalidate_range(unsigned long start, unsigned long end);
extern void dcache_clean_range(unsigned long start, unsigned long end);

struct thinker_ipc_handle {
	int initialized;
	k_thread_stack_t *ipc_transfer_thread_stack;
	struct k_thread ipc_transfer_thread;
	gcl_cb_list_t callbacks;
};

struct thinker_ipc_handle thinker_ipc_handle = {
	.initialized = 0,
};

static K_SEM_DEFINE(ipc_reply_sem, 0, 1);
K_MSGQ_DEFINE(thinker_ipc_send_msgq, sizeof(ipc_components_message_t), 10, 4);

static int thinker_ipc_build_frame_send_async(uint8_t header, int comp_cmd, uint8_t flags,
					      void *data, uint16_t len);

static int32_t thinker_ipc_wrap(ic_message_handle_info_t *handle_info,
				ic_message_msg_info_t *msg_info)
{
	uint32_t address;
	ipc_components_message_t *ipc_comp =
		(ipc_components_message_t *)&((uint8_t *)msg_info->msg)[0];

	if (thinker_ipc_handle.callbacks == NULL) {
		return 0;
	}

	if (ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_REPLY) {
		k_sem_give(&ipc_reply_sem);
		return 0;
	} else if (ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_NOTIFY) {
		if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_STARTED) {
			gcl_cb_event_dispatch(thinker_ipc_handle.callbacks,
					      THINKER_CB_EVENT_STARTED, NULL, 0);
		} else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_STOPED) {
			gcl_cb_event_dispatch(thinker_ipc_handle.callbacks,
					      THINKER_CB_EVENT_STOPPED, NULL, 0);
		} else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_RESULT) {
			address = IPC_CP2AP(ipc_comp->address);
			thinker_ipc_notify_t *result = (thinker_ipc_notify_t *)address;
			dcache_invalidate_range(address, address + ipc_comp->len);
			if (result->event == THINKER_NOTIFY_OUTPUT) {
				gcl_cb_event_dispatch(thinker_ipc_handle.callbacks,
						      THINKER_CB_EVENT_OUTPUT, result->data,
						      result->len);
			} else if (result->event == THINKER_NOTIFY_MODEL_LOADED) {
				gcl_cb_event_dispatch(thinker_ipc_handle.callbacks,
						      THINKER_CB_EVENT_MODEL_LOADED, result->data,
						      result->len);
			} else if (result->event == THINKER_NOTIFY_MODEL_UNLOADED) {
				gcl_cb_event_dispatch(thinker_ipc_handle.callbacks,
						      THINKER_CB_EVENT_MODEL_UNLOADED, result->data,
						      result->len);
			}
		}

		if (ipc_comp->hdr.req_reply) {
			thinker_ipc_build_frame_send_async(COMP_CONTEXT_IPC_GLB_REPLY,
							   ipc_comp->comp_cmd, 0, NULL, 0);
		}
	}

	return 0;
}

static int thinker_ipc_frame_build(uint8_t header, int comp_cmd, uint8_t flags, void *data,
				   uint16_t len, ipc_components_message_t *message)
{
	message->glb_cmd = header;
	message->comp_cmd = comp_cmd;
	message->comp_type = COMPONENT_THINKER_TYPE;
	message->req.flags = flags;
	message->len = len;
	message->address = (uint32_t)data;

	return 0;
}

static int thinker_ipc_frame_send(ipc_components_message_t *message)
{
	int ret;

	if ((message->address != 0) && (message->len > 0)) {
		if (!IPC_IS_PTR_IN(FLASH, AP, message->address)) {
			dcache_clean_range((unsigned long)message->address,
					   (unsigned long)(message->address + message->len));
		}
	}

	message->address = IPC_AP2CP(message->address);

	ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_THINKER, IC_MESSAGE_MSG_TYPE_CMD,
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
		if (0 < k_msgq_get(&thinker_ipc_send_msgq, &message, K_FOREVER)) {
			continue;
		}
		thinker_ipc_frame_send(&message);
	}
}

static int thinker_ipc_build_frame_send_sync(uint8_t header, int comp_cmd, uint8_t flags,
					     void *data, uint16_t len)
{
	ipc_components_message_t message;

	thinker_ipc_frame_build(header, comp_cmd, flags, data, len, &message);

	if (thinker_ipc_frame_send(&message)) {
		return -GCL_ERR_TIMEOUT;
	}

	return 0;
}

static int thinker_ipc_build_frame_send_async(uint8_t header, int comp_cmd, uint8_t flags,
					      void *data, uint16_t len)
{
	ipc_components_message_t message;

	if (thinker_ipc_frame_build(header, comp_cmd, flags, data, len, &message)) {
		return -GCL_ERR_TIMEOUT;
	}

	if (k_msgq_put(&thinker_ipc_send_msgq, &message, K_FOREVER)) {
		return GCL_ERR_INVALID_STATE;
	}

	return 0;
}

int thinker_ipc_init(gcl_cb_list_t callbacks)
{
	int ret;

	thinker_ipc_handle.callbacks = callbacks;

	if (thinker_ipc_handle.initialized) {
		return 0;
	}

	ret = ic_message_register_by_id(IC_MESSAGE_ID_THINKER, thinker_ipc_wrap, NULL);
	if (ret) {
		return ret;
	}

	thinker_ipc_handle.ipc_transfer_thread_stack = gcl_heap_caps_malloc(
		CONFIG_THINKER_IPC_THREAD_STACK, GCL_HEAP_MALLOC_SRAM | GCL_HEAP_MALLOC_32BYTE);

	k_thread_create(&thinker_ipc_handle.ipc_transfer_thread,
			thinker_ipc_handle.ipc_transfer_thread_stack,
			CONFIG_THINKER_IPC_THREAD_STACK, ipc_transfer_thread, NULL, NULL, NULL, 1,
			0, K_NO_WAIT);
	k_thread_name_set(&thinker_ipc_handle.ipc_transfer_thread, "thinker_ipc_transfer");

	thinker_ipc_handle.initialized = 1;

	return 0;
}

int thinker_ipc_deinit(void)
{
	thinker_ipc_handle.callbacks = NULL;

	return 0;
}

int thinker_ipc_comp_create(void)
{
	int ret;

	if ((ret = thinker_ipc_build_frame_send_sync(
		     COMP_CONTEXT_IPC_GLB_NEW | IPC_HEADER_REQ_REPALY, 0, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int thinker_ipc_comp_destroy(void)
{
	int ret;

	if ((ret = thinker_ipc_build_frame_send_sync(
		     COMP_CONTEXT_IPC_GLB_FREE | IPC_HEADER_REQ_REPALY, 0, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}
int thinker_ipc_comp_prepare(void)
{
	int ret;

	if ((ret = thinker_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							     IPC_HEADER_REQ_REPALY,
						     COMP_IPC_CMD_PREPARE, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int thinker_ipc_comp_reset(void)
{
	int ret;

	if ((ret = thinker_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							     IPC_HEADER_REQ_REPALY,
						     COMP_IPC_CMD_RESET, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int thinker_ipc_comp_start(void)
{
	int ret;

	if ((ret = thinker_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							     IPC_HEADER_REQ_REPALY,
						     COMP_IPC_CMD_START, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int thinker_ipc_comp_stop(void)
{
	int ret;

	if ((ret = thinker_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL |
							     IPC_HEADER_REQ_REPALY,
						     COMP_IPC_CMD_STOP, 0, NULL, 0)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}

int thinker_ipc_comp_control(thinker_ipc_control_t *control)
{
	int ret;

	if ((ret = thinker_ipc_build_frame_send_sync(
		     COMP_CONTEXT_IPC_GLB_CONTROL | IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_CONTROL, 0,
		     control, sizeof(thinker_ipc_control_t) + control->len)) != 0) {
		LOG_ERR("%s ret=%d", __func__, ret);
		return ret;
	}

	return 0;
}
