
#include <version.h>
#if (KERNEL_VERSION_MAJOR == 3)&& (KERNEL_VERSION_MINOR == 4)
#include <zephyr/logging/log.h>
#include <zephyr/kernel.h>
#else
#include <zephyr/zephyr.h>
#include <logging/log.h>
#endif

#include "errno_gcp.h"
#include "gcl_heap.h"
#include "gcl_cb_list.h"

#include "urpc_api.h"
#include "rpc_client.h"
#include "ic_stream.h"
#include "ic_proxy.h"
#include <comm_service.h>

#include "record_gcl.h"

typedef enum {
    RECORD_STATUS_NONE,
    RECORD_STATUS_INIT,
    RECORD_STATUS_START,
    RECORD_STATUS_STOP = RECORD_STATUS_INIT,
}record_status_e;

typedef struct {
    record_gcl_config_t config;
    gcl_cb_list_t cb_list;
    record_status_e status;
    struct k_mutex mutex;
}record_gcl_t;

LOG_MODULE_REGISTER(gcl_record);

static ICStream ics_c2a_obj;
ICStream *ics_c2a_inst = NULL;
record_gcl_t *record = NULL;

static int acapture_release_audio_frame(uint32_t addr)
{
    urpc_frame frame;
    frame.header.eps = CONFIG_RPC_CLIENT_EP_RECORD;
    frame.rpc.dst_id = 1;
    frame.rpc.src_id = 1;
    frame.rpc.payload[0] = (addr >> 0) & 0xff;
    frame.rpc.payload[1] = (addr >> 8) & 0xff;
    frame.rpc.payload[2] = (addr >> 16) & 0xff;
    frame.rpc.payload[3] = (addr >> 24) & 0xff;

    urpc_client_stub *_stub = urpc_mbox_get_client_stub();
    int8_t ret = urpc_send_async_client(_stub, &frame);
    if(ret != URPC_SUCCESS){
        LOG_ERR("[%s %d]urpc_open_event_client faild(%d) !\n", __FUNCTION__, __LINE__, ret);
        return -1;
    }

    return 0;
}

void acapture_get_frame(uint32_t address, uint32_t len)
{
    extern void dcache_invalidate_range(unsigned long start, unsigned long end);
    dcache_invalidate_range(address, address + len);

    // 数据流
    gcl_cb_event_dispatch(record->cb_list, RECORD_GCL_EVENT_DATA, (void *)address, len);

    //同步CP流
    acapture_release_audio_frame(address);
}

static void record_set_status(record_status_e status)
{
    record->status = status;
}

static record_status_e record_get_status(void)
{
    return record->status;
}

int record_gcl_init(record_gcl_config_t *config)
{
    if(record != NULL){
        LOG_ERR("record already initialized");
        return -GCL_ERR_INVALID_ARG;
    }

    if(config == NULL){
        return -GCL_ERR_INVALID_ARG;
    }

    if(config->sample_rate != RECORD_GCL_SAMPLE_RATE_16K){
        LOG_ERR("sample rate not support: %d",  config->sample_rate);
        return -GCL_ERR_NOT_SUPPORTED;
    }

    if(config->num_channels != RECORD_GCL_ONE_CHANNEL){
        LOG_ERR("channels num not support: %d",  config->num_channels);
        return -GCL_ERR_NOT_SUPPORTED;
    }

    if(config->sample_depth != RECORD_GCL_SAMPLE_DEPTH_16BITS){
        LOG_ERR("sample depth not support: %d",  config->sample_depth);
        return -GCL_ERR_NOT_SUPPORTED;
    }

    // 分配内存
    record = (record_gcl_t *)gcl_heap_malloc(sizeof(record_gcl_t));
    if(record == NULL){
        LOG_ERR("Record malloc failed !");
        return -GCL_ERR_NO_MEM;
    }

    record->config.sample_rate = config->sample_rate;
    record->config.num_channels = config->num_channels;
    record->config.sample_depth = config->sample_depth;

    // 创建回调链表
    record->cb_list = gcl_cb_list_create();
    if(record->cb_list == NULL){
        goto _err_record_init;
    }

    // ICStream
    ics_c2a_inst = IC_Proxy_getRemoteICStream(&ics_c2a_obj, cp2ap_record_stream_id);   
    ICStream_Consumer_syncWithProducer(ics_c2a_inst);

    k_mutex_init(&record->mutex);

    record_set_status(RECORD_STATUS_INIT);

    return GCL_OK;

_err_record_init:
    gcl_heap_free(record);
    record = NULL;

    return -GCL_ERR_NO_MEM;
}

int record_gcl_add_callback(record_gcl_event_e record_event, record_gcl_event_cb_t record_event_cb, void *arg)
{
    if(record_event_cb == NULL || record == NULL || record->cb_list == NULL){
        return -GCL_ERR_INVALID_ARG;
    }

    //TODO check record_event
    if((record_event == 0) 
        || (record_event > (RECORD_GCL_EVENT_START + RECORD_GCL_EVENT_DATA + RECORD_GCL_EVENT_STOP))){
        return -GCL_ERR_INVALID_ARG;
    }

    int ret = GCL_OK;
    ret = gcl_cb_list_add_callback(record->cb_list, record_event, (gcl_event_cb_t)record_event_cb, arg);

    return ret;
}

int record_gcl_remove_callback(record_gcl_event_cb_t record_event_cb)
{
    if(record_event_cb == NULL || record == NULL || record->cb_list == NULL){
        return -GCL_ERR_INVALID_ARG;
    }

    int ret = 0;
    ret = gcl_cb_list_remove_callback(record->cb_list, (gcl_event_cb_t)record_event_cb);

    return ret;
}

int record_gcl_start(void)
{
    if(record == NULL){
        LOG_ERR("record not malloc !");
        return -GCL_ERR_INVALID_STATE;
    }

    k_mutex_lock(&record->mutex, K_FOREVER);
    if(record_get_status() != RECORD_STATUS_INIT){
        LOG_ERR("record not initialized !");
        k_mutex_unlock(&record->mutex);
        return -GCL_ERR_INVALID_STATE;
    }

    ap2cp_acapture_start_cmd();

    gcl_cb_event_dispatch_nodata(record->cb_list, RECORD_GCL_EVENT_START);

    record_set_status(RECORD_STATUS_START);
    k_mutex_unlock(&record->mutex);

    return GCL_OK;
}

int record_gcl_stop(void)
{
    if(record == NULL){
        LOG_ERR("record not malloc !");
        return -GCL_ERR_INVALID_STATE;
    }

    k_mutex_lock(&record->mutex, K_FOREVER);
    if(record_get_status() != RECORD_STATUS_START){
        LOG_ERR("record not started !");
        k_mutex_unlock(&record->mutex);
        return -GCL_ERR_INVALID_STATE;
    }

    ap2cp_acapture_stop_cmd();

    gcl_cb_event_dispatch_nodata(record->cb_list, RECORD_GCL_EVENT_STOP);

    record_set_status(RECORD_STATUS_STOP);
    k_mutex_unlock(&record->mutex);

    return GCL_OK;
}

void record_gcl_deinit(void)
{
    if((record == NULL) 
        || (record->cb_list == NULL) 
        || (record_get_status() == RECORD_STATUS_NONE)){
        return;
    }

    if(record_get_status() == RECORD_STATUS_START){
        LOG_WRN("record is started, stop first");
        record_gcl_stop();
    }

    // release
    gcl_cb_list_clean_callbacks(record->cb_list);
    gcl_cb_list_delete(record->cb_list);

    gcl_heap_free(record);
    record = NULL;

    return;
}

//yingyang
extern void acapture_get_frame(uint32_t address, uint32_t len);
static void
_icstream_err_handle(urpc_frame* frame)
{
    LOG_DBG("%s:%d", __FUNCTION__, frame->header.magic);
}


static void c2a_producer_frames_push(urpc_frame *frame)
{
    __unused int objID = frame->rpc.payload[9];

    uint32_t frame_addr = read_u32(&(frame->rpc.payload[0]));   // 读取Share地址. 参数定义: 起始0的uint32.
    uint32_t frame_size = read_u32(&(frame->rpc.payload[4]));     // 读取: 小(bytes). 参数定义: 起始4的uint32.
    acapture_get_frame(frame_addr, frame_size);

}

static void c2a_empty_frames_push(urpc_frame *frame)
{
    __unused int objID = frame->rpc.payload[9];
    __unused uint32_t frame_addr = read_u32(&(frame->rpc.payload[0]));   // 读取Share地址. 参数定义: 起始0的uint32.
    __unused uint32_t frame_size = read_u32(&(frame->rpc.payload[4]));     // 读取: 小(bytes). 参数定义: 起始4的uint32.

}
int init_urpc_record(void){
    static urpc_handle rpc_client_handles[] = {
        [0] = {.desc = URPC_DESC("ep6.0"), .flag = URPC_FLAG_ASYNC, .handler = _icstream_err_handle},
        [1] = {.desc = URPC_DESC("ep6.1"), .flag = URPC_FLAG_ASYNC, .handler = c2a_producer_frames_push},
        [2] = {.desc = URPC_DESC("ep6.2"), .flag = URPC_FLAG_ASYNC, .handler = c2a_empty_frames_push},
    };
	RPC_Client_eps[CONFIG_RPC_CLIENT_EP_RECORD].handles = rpc_client_handles;
	RPC_Client_eps[CONFIG_RPC_CLIENT_EP_RECORD].handles_cnt = ARRAY_SIZE(rpc_client_handles);

    return 0;
}
