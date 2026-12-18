#include "errno_gcp.h"
#include "gcl_heap.h"
#include "gcs_thinker_service.h"
#include "ipc_ram.h"
#include "thinker_gcl.h"

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(gcs_thinker_service, CONFIG_GCS_THINKER_LOG_LEVEL);

static K_SEM_DEFINE(sem_wait_output, 0, 1);
static K_SEM_DEFINE(sem_wait_model_loaded, 0, 1);
static K_SEM_DEFINE(sem_wait_model_unloaded, 0, 1);
static K_SEM_DEFINE(sem_wait_engine_started, 0, 1);
static K_SEM_DEFINE(sem_wait_engine_stoppod, 0, 1);

#define MAX_MEMORY_CNT (7)
#define MAX_OUTPUT_CNT (10)

enum gcs_thinker_status {
	GCS_THINKER_STATUS_UNINIT = 0,
	GCS_THINKER_STATUS_INIT,
	GCS_THINKER_STATUS_RUNNING,
	GCS_THINKER_STATUS_PAUSE,
};

struct thinker_gcs_handle {
	enum gcs_thinker_status status;

	tMemory memory_list[MAX_MEMORY_CNT];
	uint32_t memory_cnt;

	tData outputs[MAX_OUTPUT_CNT];
	uint32_t output_cnt;
};

static struct thinker_gcs_handle thinker_handle = {
	.status = GCS_THINKER_STATUS_UNINIT,
};

extern void dcache_invalidate_range(unsigned long start, unsigned long end);
extern void dcache_clean_range(unsigned long start, unsigned long end);

static uint32_t thinker_gcl_get_tensor_size(const tData *data)
{
	uint32_t size = data->dtype_ & 0xff;
	for (uint32_t i = 0; i < data->shape_.ndim_; i++) {
		size *= data->shape_.dims_[i];
	}
	return size;
}

static void thinker_gcl_event_cb(uint32_t event, void *data, size_t len, void *priv)
{
	if (event == THINKER_CB_EVENT_OUTPUT) {
		uint32_t output_cnt;
		memcpy(&output_cnt, data, sizeof(output_cnt));
		if (output_cnt > MAX_OUTPUT_CNT) {
			LOG_ERR("output_cnt(%u) > MAX_OUTPUT_CNT(%u)", output_cnt, MAX_OUTPUT_CNT);
			return;
		}

		uint8_t *ptr = (uint8_t *)data + sizeof(uint32_t);
		for (uint32_t i = 0; i < output_cnt; i++) {
			memcpy(&thinker_handle.outputs[i], ptr, sizeof(tData));
			ptr += sizeof(tData);
		}

		thinker_handle.output_cnt = output_cnt;

		k_sem_give(&sem_wait_output);
	} else if (event == THINKER_CB_EVENT_MODEL_LOADED) {
		uint32_t memory_cnt;
		memcpy(&memory_cnt, data, sizeof(uint32_t));
		if (memory_cnt > MAX_MEMORY_CNT) {
			LOG_ERR("memory_cnt(%u) > MAX_MEMORY_CNT(%u)", memory_cnt, MAX_MEMORY_CNT);
			return;
		}

		uint8_t *ptr = (uint8_t *)data + sizeof(uint32_t);
		for (uint32_t i = 0; i < memory_cnt; i++) {
			memcpy(&thinker_handle.memory_list[i], ptr, sizeof(tMemory));
			ptr += sizeof(tMemory);
		}

		thinker_handle.memory_cnt = memory_cnt;

		k_sem_give(&sem_wait_model_loaded);
	} else if (event == THINKER_CB_EVENT_MODEL_UNLOADED) {
		memset(thinker_handle.memory_list, 0, sizeof(thinker_handle.memory_list));
		thinker_handle.memory_cnt = 0;

		k_sem_give(&sem_wait_model_unloaded);
	} else if (event == THINKER_CB_EVENT_STARTED) {
		k_sem_give(&sem_wait_engine_started);
	} else if (event == THINKER_CB_EVENT_STOPPED) {
		k_sem_give(&sem_wait_engine_stoppod);
	}
}

int thinker_service_gcs_init(void)
{
	int ret;

	if (thinker_handle.status != GCS_THINKER_STATUS_UNINIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = thinker_gcl_init();
	if (ret) {
		LOG_ERR("thinker_gcl_init failed, ret=%d", ret);
		return ret;
	}

	ret = thinker_gcl_add_callback(
		THINKER_CB_EVENT_STARTED | THINKER_CB_EVENT_STOPPED | THINKER_CB_EVENT_OUTPUT |
			THINKER_CB_EVENT_MODEL_LOADED | THINKER_CB_EVENT_MODEL_UNLOADED,
		thinker_gcl_event_cb, NULL);
	if (ret) {
		LOG_ERR("thinker_gcl_add_callback failed, ret=%d", ret);
		return ret;
	}

	thinker_handle.status = GCS_THINKER_STATUS_INIT;

	return GCL_OK;
}

void thinker_service_gcs_deinit(void)
{
	thinker_gcl_remove_callback(thinker_gcl_event_cb);

	thinker_gcl_deinit();

	thinker_handle.status = GCS_THINKER_STATUS_UNINIT;
}

int thinker_service_gcs_model_load(const void *model, uint32_t model_size, tMemory **memory_list,
				   uint32_t *memory_cnt)
{
	int ret;

	if (thinker_handle.status != GCS_THINKER_STATUS_INIT &&
	    thinker_handle.status != GCS_THINKER_STATUS_PAUSE) {
		LOG_ERR("thinker service is not init or paused");
		ret = -GCL_ERR_INVALID_STATE;
		goto err;
	}

	if (model == NULL || model_size == 0) {
		LOG_ERR("Invalid model data");
		ret = -GCL_ERR_INVALID_ARG;
		goto err;
	}

	dcache_clean_range(ROUND_DOWN((uint32_t)model, CONFIG_DCACHE_LINE_SIZE),
			   ROUND_UP((uint32_t)model + model_size, CONFIG_DCACHE_LINE_SIZE));

	ret = thinker_gcl_model_load(model, model_size);
	if (ret) {
		LOG_ERR("thinker_gcl_model_load failed, ret=%d", ret);
		goto err;
	}

	k_sem_take(&sem_wait_model_loaded, K_FOREVER);

	if (memory_list)
		*memory_list = thinker_handle.memory_list;
	if (memory_cnt)
		*memory_cnt = thinker_handle.memory_cnt;
	return GCL_OK;

err:
	if (memory_list)
		*memory_list = NULL;
	if (memory_cnt)
		*memory_cnt = 0;
	return ret;
}

int thinker_service_gcs_model_unload(void)
{
	int ret;

	if (thinker_handle.status != GCS_THINKER_STATUS_INIT &&
	    thinker_handle.status != GCS_THINKER_STATUS_PAUSE) {
		LOG_ERR("thinker service is not init or paused");
		return -GCL_ERR_INVALID_STATE;
	}

	ret = thinker_gcl_model_unload();
	if (ret) {
		LOG_ERR("thinker_gcl_model_unload failed, ret=%d", ret);
		return ret;
	}

	k_sem_take(&sem_wait_model_unloaded, K_FOREVER);

	return GCL_OK;
}

int thinker_service_gcs_start(void)
{
	if (thinker_handle.status != GCS_THINKER_STATUS_INIT &&
	    thinker_handle.status != GCS_THINKER_STATUS_PAUSE) {
		LOG_ERR("thinker service is not init");
		return -GCL_ERR_INVALID_STATE;
	}

	thinker_gcl_prepare();
	thinker_gcl_engine_start();

	k_sem_take(&sem_wait_engine_started, K_FOREVER);

	thinker_handle.status = GCS_THINKER_STATUS_RUNNING;

	return GCL_OK;
}

int thinker_service_gcs_stop(void)
{
	if (thinker_handle.status != GCS_THINKER_STATUS_RUNNING) {
		LOG_ERR("thinker service is not running");
		return -GCL_ERR_INVALID_STATE;
	}

	thinker_handle.status = GCS_THINKER_STATUS_PAUSE;

	thinker_gcl_engine_stop();

	k_sem_take(&sem_wait_engine_stoppod, K_MSEC(50));

	return GCL_OK;
}

int thinker_service_gcs_forward_ex(const tData *inputs, uint32_t input_cnt, tData **outputs,
				   uint32_t *output_cnt, uint32_t flags)
{
	int ret;

	if (thinker_handle.status != GCS_THINKER_STATUS_RUNNING) {
		LOG_ERR("thinker service is not running");
		ret = -GCL_ERR_INVALID_STATE;
		goto err;
	}

	for (uint32_t i = 0; i < input_cnt; i++) {
		const tData *input = &inputs[i];

		if (!IS_PTR_ALIGNED_BYTES(input->dptr_, CONFIG_DCACHE_LINE_SIZE)) {
			LOG_ERR("Data of input[%u] (%p) is not aligned to %u bytes", i,
				input->dptr_, CONFIG_DCACHE_LINE_SIZE);
			ret = -GCL_ERR_INVALID_ARG;
			goto err;
		}

		/* Don't touch it if it's in FLASH */
		if (!IPC_IS_PTR_IN(FLASH, AP, input->dptr_)) {
			dcache_clean_range((uint32_t)input->dptr_,
					   (uint32_t)input->dptr_ +
						   ROUND_UP(thinker_gcl_get_tensor_size(input),
							    CONFIG_DCACHE_LINE_SIZE));
		}
	}

	ret = thinker_gcl_forward(inputs, input_cnt, flags);
	if (ret) {
		LOG_ERR("thinker_gcl_forward failed, ret=%d", ret);
		goto err;
	}

	ret = k_sem_take(&sem_wait_output, K_MSEC(1000));
	if (ret) {
		LOG_ERR("Timeout waiting for output, ret=%d", ret);
		ret = -GCL_ERR_TIMEOUT;
		goto err;
	}

	for (uint32_t i = 0; i < thinker_handle.output_cnt; i++) {
		tData *output = &thinker_handle.outputs[i];

		dcache_invalidate_range(
			ROUND_DOWN((uint32_t)output->dptr_, CONFIG_DCACHE_LINE_SIZE),
			ROUND_UP((uint32_t)output->dptr_ + thinker_gcl_get_tensor_size(output),
				 CONFIG_DCACHE_LINE_SIZE));
	}

	*outputs = thinker_handle.outputs;
	if (output_cnt) {
		*output_cnt = thinker_handle.output_cnt;
	}
	return GCL_OK;

err:
	*outputs = NULL;
	if (output_cnt) {
		*output_cnt = 0;
	}
	return ret;
}
