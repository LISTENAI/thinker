#include "comm_service.h"
#include "errno_gcp.h"
#include "gcl_heap.h"
#include "hsd_utils.h"
#include "ic_message.h"
#include "ipc_comp.h"

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>

LOG_MODULE_REGISTER(ipc_comp, CONFIG_HSD_GCL_LOG_LEVEL);

#define IPC_TIMEOUT_MS (1000)

extern void dcache_invalidate_range(unsigned long start, unsigned long end);
extern void dcache_clean_range(unsigned long start, unsigned long end);

struct ipc_comp_handle {
	int initialized;
	k_thread_stack_t *ipc_transfer_thread_stack;
	struct k_thread ipc_transfer_thread;
	gcl_cb_list_t callbacks;
	uint8_t service_id;
};

struct ipc_comp_handle ipc_comp_handle = {
	.initialized = 0,
};

K_SEM_DEFINE(ipc_reply, 0, 1);
K_MSGQ_DEFINE(ipc_send_msgq, sizeof(ipc_components_message_t), 10, 4);

extern uint32_t ipc_comp_map_event(uint8_t cmd);
extern uint32_t ipc_comp_map_notify_event(uint32_t event);

static int32_t ipc_comp_wrap(ic_message_handle_info_t *handle_info, ic_message_msg_info_t *msg_info)
{
	ipc_components_message_t *ipc_comp =
		(ipc_components_message_t *)&((uint8_t *)msg_info->msg)[0];

	if (ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_REPLY) {
		k_sem_give(&ipc_reply);
		return 0;
	} else if (ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_NOTIFY) {
		if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_RESULT) {
			uint32_t addr = CP2AP_ADDRESS(ipc_comp->address);
			dcache_invalidate_range(addr, addr + ipc_comp->len);
			ipc_comp_notify_t *result = (ipc_comp_notify_t *)addr;

			uint32_t event = ipc_comp_map_notify_event(result->event);
			if (event != 0) {
				gcl_cb_event_dispatch(ipc_comp_handle.callbacks, event,
						      result->data, result->len);
			}
		} else {
			uint32_t event = ipc_comp_map_event(ipc_comp->comp_cmd);
			if (event != 0) {
				gcl_cb_event_dispatch(ipc_comp_handle.callbacks, event, NULL, 0);
			}
		}

		if (ipc_comp->hdr.req_reply) {
			ipc_comp_build_frame_send_async(COMP_CONTEXT_IPC_GLB_REPLY,
							ipc_comp->comp_cmd, 0, NULL, 0);
		}
	}

	return 0;
}

static int ipc_comp_frame_build(uint8_t header, int comp_cmd, uint8_t flags, const void *data,
				uint16_t len, ipc_components_message_t *message)
{
	message->glb_cmd = header;
	message->comp_cmd = comp_cmd;
	message->comp_type = 1;
	message->req.flags = flags;
	message->len = len;
	message->address = (uint32_t)data;

	return 0;
}

static int ipc_comp_frame_send(ipc_components_message_t *message)
{
	int ret;

	if ((message->address != 0) && (message->len > 0)) {
		if (!IS_IN_FLASH_AP(message->address)) {
			dcache_clean_range((unsigned long)message->address,
					   (unsigned long)(message->address + message->len));
		}
	}

	message->address = AP2CP_ADDRESS((uint32_t)message->address);

	ret = ic_message_msg_send_by_id(ipc_comp_handle.service_id, IC_MESSAGE_MSG_TYPE_CMD,
					(uint8_t *)message, sizeof(ipc_components_message_t));
	if (ret != URPC_SUCCESS) {
		LOG_ERR("ic_message_msg_send_by_id ret=%d", ret);
		return -GCL_ERR_TIMEOUT;
	}

	if ((message->hdr.cmd != COMP_CONTEXT_IPC_GLB_REPLY) && (message->hdr.req_reply)) {
		ret = k_sem_take(&ipc_reply, K_MSEC(IPC_TIMEOUT_MS));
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
		if (0 < k_msgq_get(&ipc_send_msgq, &message, K_FOREVER)) {
			continue;
		}
		ipc_comp_frame_send(&message);
	}
}

int ipc_comp_init(uint8_t service_id, gcl_cb_list_t callbacks)
{
	int ret;

	ipc_comp_handle.service_id = service_id;
	ipc_comp_handle.callbacks = callbacks;

	if (ipc_comp_handle.initialized) {
		return 0;
	}

	ret = ic_message_register_by_id(service_id, ipc_comp_wrap, NULL);
	if (ret) {
		return ret;
	}

	ipc_comp_handle.ipc_transfer_thread_stack = gcl_heap_caps_malloc(
		CONFIG_IPC_COMP_THREAD_STACK, GCL_HEAP_MALLOC_SRAM | GCL_HEAP_MALLOC_32BYTE);

	k_thread_create(&ipc_comp_handle.ipc_transfer_thread,
			ipc_comp_handle.ipc_transfer_thread_stack, CONFIG_IPC_COMP_THREAD_STACK,
			ipc_transfer_thread, NULL, NULL, NULL, 1, 0, K_NO_WAIT);
	k_thread_name_set(&ipc_comp_handle.ipc_transfer_thread, "ipc_comp_transfer");

	ipc_comp_handle.initialized = 1;

	return 0;
}

int ipc_comp_deinit(void)
{
	ipc_comp_handle.callbacks = NULL;

	return 0;
}

int ipc_comp_build_frame_send_sync(uint8_t header, int comp_cmd, uint8_t flags, const void *data,
				   uint16_t len)
{
	ipc_components_message_t message;

	ipc_comp_frame_build(header, comp_cmd, flags, data, len, &message);

	if (ipc_comp_frame_send(&message)) {
		return -GCL_ERR_TIMEOUT;
	}

	return 0;
}

int ipc_comp_build_frame_send_async(uint8_t header, int comp_cmd, uint8_t flags, const void *data,
				    uint16_t len)
{
	ipc_components_message_t message;

	if (ipc_comp_frame_build(header, comp_cmd, flags, data, len, &message)) {
		return -GCL_ERR_TIMEOUT;
	}

	if (k_msgq_put(&ipc_send_msgq, &message, K_FOREVER)) {
		return GCL_ERR_INVALID_STATE;
	}

	return 0;
}
