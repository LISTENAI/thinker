#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <xtensa/xos.h>

#include "cache.h"
#include "comp_mem.h"
#include "component.h"
#include "csk_malloc.h"
#include "ipc_ram.h"
#include "resource.h"
#include "thinker/thinker.h"
#include "thinker/thinker_status.h"
#include "thinker_crc.h"
#include "venus_cp.h"

#define CLOG_TAG "thinker"
#include "venus_log.h"

#define SHARE_SIZE (640 * 1024)
#define PSRAM_SIZE (5 * 1024 * 1024)

static uint8_t __attribute__((section(".dram1.bss"), aligned(32))) s_share[SHARE_SIZE];

#define DEV_TYPE_FLASH 0
#define DEV_TYPE_PSRAM 1
#define DEV_TYPE_SHARE 2
#define DEV_TYPE_UNSPECIFIED 3

#define FORWARD_FLAGS_UPDATESHAPE (1 << 0)

#define ROUND_UP(size, align) ((size + align - 1) & ~(align - 1))

enum tk_msg_event {
	MSG_FORWARD,
	MSG_MODEL_LOAD,
	MSG_MODEL_UNLOAD,
};

struct tk_msg {
	enum tk_msg_event event;
	const void *data;
	uint32_t len;
};

enum tk_control {
	TK_CONTROL_FORWARD,
	TK_CONTROL_MODEL_LOAD,
	TK_CONTROL_MODEL_UNLOAD,
};

enum tk_notify_event {
	TK_NOFITY_OUTPUT,
	TK_NOTIFY_MODEL_LOADED,
	TK_NOTIFY_MODEL_UNLOADED,
};

#define TK_MSG_COUNT (100)

enum tk_engine_state {
	TK_ENGINE_STATE_INITIALIZED = 1,
	TK_ENGINE_STATE_START,
	TK_ENGINE_STATE_STOP = TK_ENGINE_STATE_INITIALIZED,
};

struct comp_data {
	void *psram;
	void *share;

	XosThread *thread;
	uint8_t __attribute__((aligned(4))) thread_stack[XCHAL_TOTAL_SA_SIZE + 32 * 1024];

	XosMsgQueue *msg_q;

	enum tk_engine_state state;

	tMemory memory_list[7];
	int32_t memory_cnt;
	uint32_t use_psram_size;
	uint32_t use_share_size;

	tModelHandle model;
	tExecHandle exec;
};

static struct comp_device comp_device;
static struct comp_data comp_data;

static int32_t tk_thread(void *arg, int32_t wake);

static void *
tk_alloc_share(struct comp_data *comp_data, uint32_t size)
{
	uint32_t offset = ROUND_UP(comp_data->use_share_size, 64);
	uint32_t next = offset + ROUND_UP(size, 64);

	if (next > SHARE_SIZE) {
		return NULL;
	}

	comp_data->use_share_size = next;
	return (uint8_t *)comp_data->share + offset;
}

static void *
tk_alloc_psram(struct comp_data *comp_data, uint32_t size)
{
	uint32_t offset = ROUND_UP(comp_data->use_psram_size, 64);
	uint32_t next = offset + ROUND_UP(size, 64);

	if (next > PSRAM_SIZE) {
		return NULL;
	}

	comp_data->use_psram_size = next;
	return (uint8_t *)comp_data->psram + offset;
}

static uint32_t
tk_get_tensor_size(const tData *data)
{
	uint32_t size = data->dtype_ & 0xff;
	for (uint32_t i = 0; i < data->shape_.ndim_; i++) {
		size *= data->shape_.dims_[i];
	}
	return size;
}

static int
tk_model_load(struct comp_device *dev, const uint8_t *addr, uint32_t size)
{
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;
	tStatus st;

	CLOGI("Loading model from %p, size: %d", addr, size);

	st = tGetMemoryPlan(
		comp_data->memory_list, &comp_data->memory_cnt, (const int8_t *)addr, (const uint64_t)size);
	if (st != T_SUCCESS) {
		CLOGE("tGetMemoryPlan failed: %d", st);
		return -1;
	}

	for (uint32_t i = 0; i < comp_data->memory_cnt; i++) {
		if (comp_data->memory_list[i].dptr_ != NULL) {
			CLOGI("* Using exist [%d]: %p, size: %d", i,
				(uint8_t *)(uintptr_t)comp_data->memory_list[i].dptr_,
				(uint32_t)comp_data->memory_list[i].size_);
			continue;
		}

		if (comp_data->memory_list[i].dev_type_ == DEV_TYPE_PSRAM ||
			comp_data->memory_list[i].dev_type_ == DEV_TYPE_UNSPECIFIED) {
			comp_data->memory_list[i].dptr_ =
				(addr_type)(uintptr_t)tk_alloc_psram(comp_data, comp_data->memory_list[i].size_);
			if (comp_data->memory_list[i].dptr_ == 0) {
				CLOGE("PSRAM memory[%d] not enough, request: %d, used: %d, capacity: %d",
						i,
						(uint32_t)comp_data->memory_list[i].size_,
						comp_data->use_psram_size,
						PSRAM_SIZE);
				return -1;
			}

			CLOGI("* Alloc PSRAM [%d]: %p, size: %d", i, (uint8_t *)comp_data->memory_list[i].dptr_,
				(uint32_t)comp_data->memory_list[i].size_);
		} else if (comp_data->memory_list[i].dev_type_ == DEV_TYPE_SHARE) {
			comp_data->memory_list[i].dptr_ =
				(addr_type)(uintptr_t)tk_alloc_share(comp_data, comp_data->memory_list[i].size_);
			if (comp_data->memory_list[i].dptr_ == 0) {
				CLOGE("Share memory not enough");
				return -1;
			}

			CLOGI("* Alloc share [%d]: %p, size: %d", i, (uint8_t *)comp_data->memory_list[i].dptr_,
				(uint32_t)comp_data->memory_list[i].size_);
		}
	}

	CLOGI("Total PSRAM memory used: %d", comp_data->use_psram_size);
	CLOGI("Total share memory used: %d", comp_data->use_share_size);

	st = tModelInit(&comp_data->model, (const int8_t *)addr, (const uint64_t)size,
		comp_data->memory_list, comp_data->memory_cnt);
	if (st != T_SUCCESS) {
		CLOGE("tModelInit failed: %d", st);
		return -1;
	}

	CLOGI("Model loaded");

	return 0;
}

static void
tk_model_unload(struct comp_device *dev)
{
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;

	if (comp_data->model) {
		tModelFini(comp_data->model);
		comp_data->model = 0;
	}

	memset(comp_data->psram, 0, PSRAM_SIZE);
	memset(comp_data->share, 0, SHARE_SIZE);

	comp_data->use_psram_size = 0;
	comp_data->use_share_size = 0;
}

static struct comp_device *
tk_create(void)
{
	struct comp_device *dev = &comp_device;
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;
	tStatus st;

	if (dev->initialized) {
		return dev;
	}

	comp_data->msg_q = malloc(XOS_MSGQ_SIZE(TK_MSG_COUNT, sizeof(struct tk_msg)));
	xos_msgq_create(comp_data->msg_q, TK_MSG_COUNT, sizeof(struct tk_msg), 0);

	comp_data->thread = malloc(sizeof(XosThread));
	xos_thread_create(comp_data->thread, NULL, tk_thread, dev, "tk", comp_data->thread_stack,
		sizeof(comp_data->thread_stack), 5, NULL, 0);

	comp_data->psram = comp_mem_alloc_by_id(COMP_DRIVER_TYPE_THINKER, PSRAM_SIZE);
	if (comp_data->psram == NULL) {
		CLOGE("alloc psram failed, request: %d, component pool: %d, PSRAM segment: 0x%x",
			PSRAM_SIZE, CONFIG_COMPONENT_MEM_SIZE, CONFIG_PSRAM_SEG_SIZE);
		return NULL;
	}
	memset(comp_data->psram, 0, PSRAM_SIZE);

	comp_data->share = s_share;
	memset(comp_data->share, 0, SHARE_SIZE);

	const char *version = tGetVersion(0);
	CLOGI("thinker version: %s", version);

	st = tInitialize();
	if (st != T_SUCCESS) {
		CLOGE("tInitialize failed: %d", st);
		return NULL;
	}

	comp_data->state = TK_ENGINE_STATE_INITIALIZED;

	dev->initialized = true;

	return dev;
}

static int
tk_destroy(struct comp_device *dev)
{
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;

	if (!dev->initialized) {
		return 0;
	}

	xos_thread_delete(comp_data->thread);

	xos_msgq_delete(comp_data->msg_q);
	free(comp_data->msg_q);

	tUninitialize();

	comp_mem_free_by_id(COMP_DRIVER_TYPE_THINKER, comp_data->psram);
	comp_data->psram = NULL;

	dev->initialized = false;

	return 0;
}

static int
tk_prepare(struct comp_device *dev, comp_res_info_t *res)
{
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;

	if (comp_data->model) {
		CLOGD("Model already loaded");
		return 0;
	}

	if (TK_MODEL_RES_ADDR != FLASH_BASE && TK_MODEL_RES_SIZE != 0) {
		tk_model_load(dev, (const uint8_t *)TK_MODEL_RES_ADDR, (uint32_t)TK_MODEL_RES_SIZE);
	}

	return 0;
}

static int
tk_reset(struct comp_device *dev)
{
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;

	tk_model_unload(dev);

	return 0;
}

static int
tk_start(struct comp_device *dev)
{
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;
	tStatus st;

	if (comp_data->state != TK_ENGINE_STATE_INITIALIZED) {
		CLOGE("thinker not initialized");
		return -1;
	}

	if (!comp_data->model) {
		CLOGE("model not loaded");
		return -1;
	}

	st = tCreateExecutor(
		comp_data->model, &comp_data->exec, comp_data->memory_list, comp_data->memory_cnt);
	if (st != T_SUCCESS) {
		CLOGE("tCreateExecutor failed: %d", st);
		return -1;
	}

	comp_data->state = TK_ENGINE_STATE_START;

	dev->ipc_comp->send_sync(dev, COMP_CONTEXT_IPC_GLB_NOTIFY | IPC_HEADER_REQ_REPALY,
		COMP_IPC_CMD_NOTIFY_STARTED, 0, NULL, 0);

	return 0;
}

static int
tk_stop(struct comp_device *dev)
{
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;

	if (comp_data->state != TK_ENGINE_STATE_START) {
		CLOGE("thinker not started");
		return -1;
	}

	tReleaseExecutor(comp_data->exec);
	comp_data->exec = 0;

	comp_data->state = TK_ENGINE_STATE_STOP;

	dev->ipc_comp->send_sync(dev, COMP_CONTEXT_IPC_GLB_NOTIFY | IPC_HEADER_REQ_REPALY,
		COMP_IPC_CMD_NOTIFY_STOPED, 0, NULL, 0);

	return 0;
}

static int
tk_control(struct comp_device *dev, comp_ipc_control_t *control)
{
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;
	struct tk_msg msg;

	switch (control->control) {
		case TK_CONTROL_FORWARD:
			msg.event = MSG_FORWARD;
			msg.data = (const void *)control->data;
			msg.len = control->len;
			xos_msgq_put(comp_data->msg_q, (uint32_t *)&msg);
			break;
		case TK_CONTROL_MODEL_LOAD:
			msg.event = MSG_MODEL_LOAD;
			msg.data = (const void *)control->data;
			msg.len = control->len;
			xos_msgq_put(comp_data->msg_q, (uint32_t *)&msg);
			break;
		case TK_CONTROL_MODEL_UNLOAD:
			msg.event = MSG_MODEL_UNLOAD;
			msg.data = NULL;
			msg.len = 0;
			xos_msgq_put(comp_data->msg_q, (uint32_t *)&msg);
			break;
		default:
			CLOGE("Invalid control: %d", control->control);
			break;
	}

	return 0;
}

static int
tk_engine_model_load(struct comp_device *dev, const uint8_t *data, uint32_t len)
{
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;
	const uint8_t *model_addr;
	uint32_t model_size;
	tMemory *memory;
	comp_ipc_notify_t *notify;
	uint8_t *notify_data;
	int ret;

	if (comp_data->state == TK_ENGINE_STATE_START) {
		CLOGE("thinker not stopped");
		return 0;
	}

	if (data == NULL) {
		CLOGE("data is NULL");
		return -1;
	} else if (len != sizeof(uint32_t) * 2) {
		CLOGE("Invalid data len: %d", len);
		return -1;
	}

	memcpy(&model_addr, &data[sizeof(uint32_t) * 0], sizeof(uint32_t));
	memcpy(&model_size, &data[sizeof(uint32_t) * 1], sizeof(uint32_t));

	model_addr = (const uint8_t *)IPC_AP2CP(model_addr);
	dcache_invalidate_range((uint32_t)model_addr, (uint32_t)model_addr + model_size);

	ret = tk_model_load(dev, model_addr, model_size);
	if (ret != 0) {
		return ret;
	}

	notify = csk_aligned_malloc(
		sizeof(comp_ipc_notify_t) + sizeof(uint32_t) + sizeof(tMemory) * comp_data->memory_cnt,
		COMP_CACHE_LINE_SIZE);
	if (notify == NULL) {
		CLOGE("csk_aligned_malloc failed");
		return -ENOMEM;
	}

	notify_data = notify->data;

	memcpy(notify_data, &comp_data->memory_cnt, sizeof(uint32_t));
	notify_data += sizeof(uint32_t);

	for (int32_t i = 0; i < comp_data->memory_cnt; i++) {
		memcpy(notify_data, &comp_data->memory_list[i], sizeof(tMemory));

		memory = (tMemory *)notify_data;
		memory->dptr_ = (addr_type)IPC_CP2AP(memory->dptr_);

		notify_data += sizeof(tMemory);
	}

	notify->len = notify_data - notify->data;
	notify->event = TK_NOTIFY_MODEL_LOADED;

	dev->ipc_comp->send_sync(dev, COMP_CONTEXT_IPC_GLB_NOTIFY | IPC_HEADER_REQ_REPALY,
		COMP_IPC_CMD_NOTIFY_RESULT, 0, notify, COMP_IPC_NOTIFY_DATA_ALIGN(notify->len));

	csk_free(notify);

	return 0;
}

static int
tk_engine_model_unload(struct comp_device *dev)
{
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;
	comp_ipc_notify_t *notify;

	if (comp_data->state == TK_ENGINE_STATE_START) {
		CLOGE("thinker not stopped");
		return 0;
	}

	tk_model_unload(dev);

	notify = csk_aligned_malloc(sizeof(comp_ipc_notify_t), COMP_CACHE_LINE_SIZE);
	if (notify == NULL) {
		CLOGE("csk_aligned_malloc failed");
		return -ENOMEM;
	}

	notify->len = 0;
	notify->event = TK_NOTIFY_MODEL_UNLOADED;

	dev->ipc_comp->send_sync(dev, COMP_CONTEXT_IPC_GLB_NOTIFY | IPC_HEADER_REQ_REPALY,
		COMP_IPC_CMD_NOTIFY_RESULT, 0, notify, COMP_IPC_NOTIFY_DATA_ALIGN(notify->len));

	csk_free(notify);

	return 0;
}

static int
tk_engine_forward(struct comp_device *dev, const uint8_t *data, uint32_t len)
{
	CLOGI("CP --------> Forward start");
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;
	uint32_t input_cnt;
	tData input;
	bool has_flags;
	uint32_t flags = 0;
	uint32_t output_cnt;
	tData output;
	comp_ipc_notify_t *notify;
	uint8_t *notify_data;
	tStatus st;

	CLOGI("Forward start, len: %d", len);

	if (comp_data->state != TK_ENGINE_STATE_START) {
		CLOGE("thinker not started");
		return 0;
	}

	if (data == NULL) {
		CLOGE("data is NULL");
		return -1;
	} else if (len < sizeof(uint32_t)) {
		CLOGE("Invalid data len: %d", len);
		return -1;
	}

	memcpy(&input_cnt, data, sizeof(uint32_t));
	data += sizeof(uint32_t);

	if (len == sizeof(uint32_t) + sizeof(tData) * input_cnt) {
		has_flags = false;
	} else if (len == sizeof(uint32_t) + sizeof(tData) * input_cnt + sizeof(uint32_t)) {
		has_flags = true;
	} else {
		CLOGE("Mismatch data len: %d (inputs: %d)", len, input_cnt);
		return -1;
	}

	if (input_cnt != tGetInputCount(comp_data->model)) {
		CLOGE("Mismatch input count: %d", input_cnt);
		return -1;
	}

	if (has_flags) {
		memcpy(&flags, data + sizeof(tData) * input_cnt, sizeof(uint32_t));
	}

	for (int32_t i = 0; i < input_cnt; i++) {
		void *ap_dptr;
		uint32_t tensor_size;
		tData ap_input;

		memcpy(&ap_input, data, sizeof(tData));
		data += sizeof(tData);
		ap_dptr = ap_input.dptr_;

		st = tGetInputInfo(comp_data->exec, i, &input);
		if (st != T_SUCCESS) {
			CLOGE("tGetInputInfo failed: %d", st);
			return -1;
		}
		if (flags & FORWARD_FLAGS_UPDATESHAPE) {
			input.dtype_ = ap_input.dtype_;
			input.shape_ = ap_input.shape_;
		}

		input.dptr_ = (void *)IPC_AP2CP(ap_dptr);
		tensor_size = tk_get_tensor_size(&input);
		if (input.dptr_ == NULL && tensor_size != 0) {
			CLOGE("Invalid input[%d] data ptr", i);
			return -1;
		}

		dcache_invalidate_range((uint32_t)input.dptr_, (uint32_t)input.dptr_ + tensor_size);
		st = tSetInput(comp_data->exec, i, &input);
		if (st != T_SUCCESS) {
			CLOGE("tSetInput failed: %d", st);
			return -1;
		}
		CLOGI("Input[%d] set success, size: %d", i, tensor_size);
	}

	if (flags & FORWARD_FLAGS_UPDATESHAPE) {
		st = tUpdateShape(comp_data->exec, NULL, NULL, 0);
		if (st != T_SUCCESS) {
			CLOGE("tUpdateShape failed: %d", st);
			return -1;
		}
		CLOGI("Update input shape success");
	}
	
	uint64_t forward_start = xos_get_system_cycles();

	CLOGI("tForward begain");
	uint64_t start_cycles = xos_get_system_cycles();
	st = tForward(comp_data->exec);
	uint64_t end_cycles = xos_get_system_cycles();
	if (st != T_SUCCESS) {
		CLOGE("tForward failed: %d", st);
		return -1;
	}
	uint64_t forward_us = xos_cycles_to_usecs(end_cycles - start_cycles);
	CLOGI("tForward cost: %u.%02u ms", (uint32_t)(forward_us / 1000UL),
	      (uint32_t)((forward_us % 1000UL) / 10UL));
	CLOGI("tForward success");

	output_cnt = tGetOutputCount(comp_data->model);

	notify = csk_aligned_malloc(
		sizeof(comp_ipc_notify_t) + sizeof(uint32_t) + sizeof(tData) * output_cnt,
		COMP_CACHE_LINE_SIZE);
	if (notify == NULL) {
		CLOGE("csk_aligned_malloc failed");
		return 0;
	}

	notify_data = notify->data;

	memcpy(notify_data, &output_cnt, sizeof(uint32_t));
	notify_data += sizeof(uint32_t);

	for (int32_t i = 0; i < output_cnt; i++) {
		st = tGetOutput(comp_data->exec, i, &output);
		if (st != T_SUCCESS) {
			CLOGE("tGetOutput failed: %d", st);
			return -1;
		}

		uint32_t crc = crc32_calc((const uint8_t *)output.dptr_,
					  tk_get_tensor_size(&output));
		CLOGI("crc32_calc = 0x%08x, name = %s", crc,
		      tGetOutputName(comp_data->model, i));

		dcache_clean_range(
			(uint32_t)output.dptr_, (uint32_t)output.dptr_ + tk_get_tensor_size(&output));

		output.dptr_ = (void *)IPC_CP2AP(output.dptr_);

		memcpy(notify_data, &output, sizeof(tData));
		notify_data += sizeof(tData);
		CLOGI("Output[%d] get success, size: %d", i, tk_get_tensor_size(&output));
	}

	notify->len = notify_data - notify->data;
	notify->event = TK_NOFITY_OUTPUT;

	dev->ipc_comp->send_sync(dev, COMP_CONTEXT_IPC_GLB_NOTIFY | IPC_HEADER_REQ_REPALY,
		COMP_IPC_CMD_NOTIFY_RESULT, 0, notify, COMP_IPC_NOTIFY_DATA_ALIGN(notify->len));

	csk_free(notify);

	CLOGI("Forward end, inputs: %d, outputs: %d", input_cnt, output_cnt);

	return 0;
}

static int32_t
tk_thread(void *arg, int32_t wake)
{
	struct comp_device *dev = (struct comp_device *)arg;
	struct comp_data *comp_data = (struct comp_data *)dev->comp_data;
	struct tk_msg msg;

	while (true) {
		xos_msgq_get(comp_data->msg_q, (uint32_t *)&msg);

		switch (msg.event) {
			case MSG_FORWARD:
				tk_engine_forward(dev, (const uint8_t *)msg.data, msg.len);
				break;
			case MSG_MODEL_LOAD:
				tk_engine_model_load(dev, (const uint8_t *)msg.data, msg.len);
				break;
			case MSG_MODEL_UNLOAD:
				tk_engine_model_unload(dev);
				break;
			default:
				break;
		}
	}

	return 0;
}

static struct comp_driver comp_driver = {
	.type = COMP_DRIVER_TYPE_THINKER,
	.ops =
		{
			.create = tk_create,
			.destroy = tk_destroy,
			.prepare = tk_prepare,
			.reset = tk_reset,
			.start = tk_start,
			.stop = tk_stop,
			.control = tk_control,
		},
};

static struct comp_driver_info driver_info = {
	.driver = &comp_driver,
};

static struct comp_device comp_device = {
	.initialized = false,
	.driver = &comp_driver,
	.comp_data = &comp_data,
};

static void
sys_comp_tk_init(void)
{
	comp_register(&driver_info);
}

DECLARE_COMP_MODULE(sys_comp_tk_init);
