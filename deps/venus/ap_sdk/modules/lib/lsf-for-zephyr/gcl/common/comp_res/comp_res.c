
#include "private_include/comp_res_ipc.h"

#include <zephyr/logging/log.h>
#include <zephyr/kernel.h>

#include <comp_res_gcl.h>
#include <errno_gcp.h>
#include <gcl_heap.h>
#include <urpc_api.h>
#include <ic_message.h>
LOG_MODULE_REGISTER(gcl_comp_res, LOG_LEVEL_INF);

typedef enum {

	COMP_RES_STATE_UNINIT = 0,
	COMP_RES_STATE_INIT,

} comp_res_state_e;
typedef struct {
	comp_res_state_e state;
} comp_res_handle_t;

static comp_res_handle_t comp_res = {
	.state = COMP_RES_STATE_UNINIT,
};

#define COMPONENT_COMP_RES_TYPE (1)
#define IPC_TIMOUT_MS		(1000)

#define IS_IN_NANDFLASH_AP(addr) ((uint32_t)addr >= 0x58000000)
#define IS_IN_FLASH_AP(addr)                                                                       \
	(((uint32_t)addr >= 0x18000000) && ((uint32_t)addr < 0x18000000 + 32 * 1024 * 1024))
#define IS_IN_PSRAM_AP(addr)                                                                       \
	(((uint32_t)addr >= 0x30000000) && ((uint32_t)addr < 0x30000000 + 8 * 1024 * 1024))
#define IS_IN_RAM_AP(addr) (((uint32_t)addr >= 0x80000) && ((uint32_t)addr < 0x80000 + 320 * 1024))

#define IS_IN_FLASH_CP(addr)                                                                       \
	(((uint32_t)addr >= 0x68000000) && ((uint32_t)addr < 0x68000000 + 32 * 1024 * 1024))
#define IS_IN_PSRAM_CP(addr)                                                                       \
	(((uint32_t)addr >= 0x60000000) && ((uint32_t)addr < 0x60000000 + 8 * 1024 * 1024))
#define IS_IN_RAM_CP(addr)                                                                         \
	(((uint32_t)addr >= 0x20080000) && ((uint32_t)addr < 0x20080000 + 320 * 1024))
#define IS_IN_NANDFLASH_CP(addr) ((uint32_t)addr >= 0x70000000)

#define AP2CP_ADDRESS(addr)                                                                        \
	(IS_IN_PSRAM_AP(addr)                                                                      \
		 ? ((uint32_t)addr + 0x30000000)                                                   \
		 : (IS_IN_FLASH_AP(addr) ? ((uint32_t)addr + 0x50000000)                           \
					 : (IS_IN_RAM_AP(addr) ? ((uint32_t)addr + 0x20000000)     \
							       : (IS_IN_NANDFLASH_AP(addr)         \
									  ? (addr + 0x10000000)    \
									  : (addr)))))

#define CP2AP_ADDRESS(addr)                                                                        \
	(IS_IN_PSRAM_CP(addr)                                                                      \
		 ? ((uint32_t)addr - 0x30000000)                                                   \
		 : (IS_IN_FLASH_CP(addr) ? ((uint32_t)addr - 0x50000000)                           \
					 : (IS_IN_RAM_CP(addr) ? ((uint32_t)addr - 0x20000000)     \
							       : (IS_IN_NANDFLASH_CP(addr)         \
									  ? (addr - 0x10000000)    \
									  : (addr)))))

extern void dcache_invalidate_range(unsigned long start, unsigned long end);
extern void dcache_clean_range(unsigned long start, unsigned long end);

static K_SEM_DEFINE(ipc_reply_sem, 0, 1);
static int res_load_ipc(gcl_comp_res_mgr_ipc_t *res, uint32_t len);
static int32_t ipc_cb_wrap(ic_message_handle_info_t *handle_info, ic_message_msg_info_t* msg_info);

int gcl_comps_res_load(gcl_comp_res_mgr_ipc_t *res)
{

	int ret;
	uint32_t mgr_len;
	void *pdata;

	if (comp_res.state == COMP_RES_STATE_UNINIT) {
		ic_message_register_by_id(IC_MESSAGE_ID_COMP_RES, ipc_cb_wrap, NULL);
	}

#define COMP_RES_CONNECT_TIMEOUT 2000
	uint32_t time =  k_uptime_get_32();
	while(!ic_message_remote_is_connected(IC_MESSAGE_ID_COMP_RES)) {
		k_usleep(100);
		if ((k_uptime_get_32() - time) >= COMP_RES_CONNECT_TIMEOUT) {
			LOG_ERR("wait ic message remote connect timeout, id:%d", IC_MESSAGE_ID_COMP_RES);
			break;
		}
	}

	mgr_len =
		sizeof(gcl_comp_res_mgr_ipc_t) + res->number * sizeof(gcl_comp_res_mgr_item_ipc_t);
	pdata = gcl_heap_caps_malloc(mgr_len, GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
	memcpy(pdata, res, mgr_len);
	ret = res_load_ipc(pdata, mgr_len);

	gcl_heap_free(pdata);
	return ret;
}

static int32_t ipc_cb_wrap(ic_message_handle_info_t *handle_info, ic_message_msg_info_t* msg_info)
{
	(void)handle_info;

	ipc_components_message_t *ipc_comp = (ipc_components_message_t *)msg_info->msg;

	if (ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_REPLY) {
		k_sem_give(&ipc_reply_sem);
		return 0;
	}

	return 0;
}

static int ipc_frame_build(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len,
			   ipc_components_message_t *message)
{
	message->glb_cmd = header;
	message->comp_cmd = comp_cmd;
	message->comp_type = COMPONENT_COMP_RES_TYPE;
	message->req.flags = flags;
	message->len = len;
	message->address = (uint32_t)data;

	return 0;
}

static int ipc_frame_send(ipc_components_message_t *message)
{
	int ret;

	if ((message->address != 0) && (message->len > 0)) {
		if (!IS_IN_FLASH_AP(message->address)) {
			dcache_clean_range((unsigned long)message->address,
					   (unsigned long)(message->address + message->len));
		}
	}

	message->address = AP2CP_ADDRESS((uint32_t)message->address);

	ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_COMP_RES, IC_MESSAGE_MSG_TYPE_CMD,
					   (uint8_t *)message, sizeof(ipc_components_message_t));
	if (ret != URPC_SUCCESS) {
		LOG_ERR("[%s %d]urpc_send_async_client faild(%d) !\n", __FUNCTION__, __LINE__, ret);
		return -GCL_ERR_TIMEOUT;
	}

	if ((message->hdr.cmd != COMP_CONTEXT_IPC_GLB_REPLY) && (message->hdr.req_reply)) {
		ret = k_sem_take(&ipc_reply_sem, K_MSEC(IPC_TIMOUT_MS));
		if (ret != 0) {
			LOG_ERR("[%s %d]urpc_send_async_client hdr(0x%x) timeout(%d) !\n",
				__FUNCTION__, __LINE__, message->glb_cmd, IPC_TIMOUT_MS);
			return -GCL_ERR_TIMEOUT;
		}
	}

	return 0;
}

static int ipc_build_frame_send_sync(uint8_t header, int comp_cmd, uint8_t flags, void *data,
				     uint16_t len)
{
	ipc_components_message_t message;
	int ret;

	ipc_frame_build(header, comp_cmd, flags, data, len, &message);

	if (0 != (ret = ipc_frame_send(&message))) {
		return -GCL_ERR_TIMEOUT;
	}
	return 0;
}

static int res_load_ipc(gcl_comp_res_mgr_ipc_t *res, uint32_t len)
{
	int ret;

	if (0 != (ret = ipc_build_frame_send_sync(
			  COMP_CONTEXT_IPC_GLB_CONTROL | IPC_HEADER_REQ_REPALY, 0, 0, res, len))) {
		return -GCL_ERR_TIMEOUT;
	}
	return 0;
}
