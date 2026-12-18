#include "res_manager.h"
#include "disk_mem.h"
#include <xtensa/xos.h>
// #include "app_constants.h"
#include "cache.h"

#ifndef TASK_PRIO_BELOW_NORMAL
#define TASK_PRIO_BELOW_NORMAL	(4)
#endif

#ifndef TASK_PRIO_NORMAL
#define TASK_PRIO_NORMAL	(6)
#endif
#ifndef TASK_PRIO_ABOVE_NORMAL
#define TASK_PRIO_ABOVE_NORMAL	(8)
#endif


#define CLOG_LEVEL              CLOG_LEVEL_DBG
#include "venus_log.h"

#define FETCH_TIMEOUT_MS   (3000)

#define OCR_RES_FLASH_ADDR      (CONFIG_OCR_RESOURCE_NAND_ADDR)
#define XTTS_RES_FLASH_ADDR     (CONFIG_XTTS_RESOURCE_NAND_ADDR)       
#define TRANS_RES_FLASH_ADDR    (CONFIG_TRANS_RESOURCE_NAND_ADDR)       
#define WSP_DECODER_RES_FLASH_ADDR    (CONFIG_WSP_DECODER_RES_NAND_ADDR)       
#define WSP_ENCODER_RES_FLASH_ADDR    (CONFIG_WSP_ENCODER_RES_NAND_ADDR)       

//XTTS前置资源块信息
#define OCR_RES_OFFSET      (0)
#define XTTS_RES_A_OFFSET   (OCR_RES_OFFSET + RES_UPPER_ALIGN(OCR_RES_LEN))
#define XTTS_RES_A_LEN      (FETCH_BUF_SIZE - RES_UPPER_ALIGN(OCR_RES_LEN))
#define XTTS_RES_B_OFFSET   (XTTS_RES_A_OFFSET - XTTS_RES_B_LEN)
#define XTTS_RES_B_LEN      (RES_UPPER_ALIGN(XTTS_RES_LEN) - XTTS_RES_A_LEN)
#define TRANS_RES_A_OFFSET  (0)
#define TRANS_RES_A_LEN     (FETCH_BUF_SIZE - RES_UPPER_ALIGN(XTTS_RES_LEN))
#define TRANS_RES_B_OFFSET  (TRANS_RES_A_OFFSET + TRANS_RES_A_LEN)
#define TRANS_RES_B_LEN     (RES_UPPER_ALIGN(TRANS_RES_LEN) - TRANS_RES_A_LEN)

//XTTS后置资源块信息
#define OCR_RES_OFFSET          (0)
#define TRANS_RES_A_OFFSET2     (OCR_RES_OFFSET + RES_UPPER_ALIGN(OCR_RES_LEN))
#define TRANS_RES_A_LEN2        (FETCH_BUF_SIZE - RES_UPPER_ALIGN(OCR_RES_LEN))
#define TRANS_RES_B_OFFSET2     (TRANS_RES_A_OFFSET2 - TRANS_RES_B_LEN2)
#define TRANS_RES_B_LEN2        (RES_UPPER_ALIGN(TRANS_RES_LEN) - TRANS_RES_A_LEN2)
#define XTTS_RES_A_OFFSET2      (0)
#define XTTS_RES_A_LEN2         (FETCH_BUF_SIZE - RES_UPPER_ALIGN(TRANS_RES_LEN))
#define XTTS_RES_B_OFFSET2      (XTTS_RES_A_OFFSET2 + XTTS_RES_A_LEN2)
#define XTTS_RES_B_LEN2         (RES_UPPER_ALIGN(XTTS_RES_LEN) - XTTS_RES_A_LEN2)


chunk_t res_chunk_xtts_preposition[]={
    {
        .type = OCR_TOTAL,
        .chunk_uint = {.offset = 0, .size = RES_UPPER_ALIGN(OCR_RES_LEN), .flash_addr = OCR_RES_FLASH_ADDR},
    },

    {
        .type = XTTS_PARTA,
        .chunk_uint = {.offset = XTTS_RES_A_OFFSET, .size = XTTS_RES_A_LEN, .flash_addr = XTTS_RES_FLASH_ADDR + XTTS_RES_B_LEN},
    },

    {
        .type = XTTS_PARTB,
        .chunk_uint = {.offset = XTTS_RES_B_OFFSET, .size = XTTS_RES_B_LEN, .flash_addr = XTTS_RES_FLASH_ADDR},
    },   

    {
        .type = XTTS_TOTAL,
        .chunk_uint = {.offset = XTTS_RES_B_OFFSET, .size = RES_UPPER_ALIGN(XTTS_RES_LEN), .flash_addr = XTTS_RES_FLASH_ADDR},
    },   

    {
        .type = TRANS_PARTA,
        .chunk_uint = {.offset = TRANS_RES_A_OFFSET, .size = TRANS_RES_A_LEN, .flash_addr = TRANS_RES_FLASH_ADDR},
    },  

    {
        .type = TRANS_PARTB,
        .chunk_uint = {.offset = TRANS_RES_B_OFFSET, .size = TRANS_RES_B_LEN, .flash_addr = TRANS_RES_FLASH_ADDR + TRANS_RES_A_LEN},
    },  

    {
        .type = TRANS_TOTAL,
        .chunk_uint = {.offset = TRANS_RES_A_OFFSET, .size = RES_UPPER_ALIGN(TRANS_RES_LEN), .flash_addr = TRANS_RES_FLASH_ADDR},
    },  
    {
        .type = WSP_TOTAL,
        .chunk_uint = {.offset = 0, .size = RES_UPPER_ALIGN(CONFIG_WSP_ENCODER_RES_NAND_SIZE) + RES_UPPER_ALIGN(CONFIG_WSP_DECODER_RES_NAND_SIZE), .flash_addr = WSP_ENCODER_RES_FLASH_ADDR},
    }, 
};

chunk_t res_chunk_xtts_postposition[]={
    {
        .type = OCR_TOTAL,
        .chunk_uint = {.offset = 0, .size = RES_UPPER_ALIGN(OCR_RES_LEN), .flash_addr = OCR_RES_FLASH_ADDR},
    },

    {
        .type = XTTS_PARTA,
        .chunk_uint = {.offset = XTTS_RES_A_OFFSET2, .size = XTTS_RES_A_LEN2, .flash_addr = XTTS_RES_FLASH_ADDR},
    },

    {
        .type = XTTS_PARTB,
        .chunk_uint = {.offset = XTTS_RES_B_OFFSET2, .size = XTTS_RES_B_LEN2, .flash_addr = XTTS_RES_FLASH_ADDR + XTTS_RES_A_LEN2},
    },   

    {
        .type = XTTS_TOTAL,
        .chunk_uint = {.offset = XTTS_RES_A_OFFSET2, .size = RES_UPPER_ALIGN(XTTS_RES_LEN), .flash_addr = XTTS_RES_FLASH_ADDR},
    },   

    {
        .type = TRANS_PARTA,
        .chunk_uint = {.offset = TRANS_RES_A_OFFSET2, .size = TRANS_RES_A_LEN2, .flash_addr = TRANS_RES_FLASH_ADDR + TRANS_RES_B_LEN2},
    },  

    {
        .type = TRANS_PARTB,
        .chunk_uint = {.offset = TRANS_RES_B_OFFSET2, .size = TRANS_RES_B_LEN2, .flash_addr = TRANS_RES_FLASH_ADDR},
    },  

    {
        .type = TRANS_TOTAL,
        .chunk_uint = {.offset = TRANS_RES_B_OFFSET2, .size = RES_UPPER_ALIGN(TRANS_RES_LEN), .flash_addr = TRANS_RES_FLASH_ADDR},
    },  
    {
        .type = WSP_TOTAL,
        .chunk_uint = {.offset = 0, .size = RES_UPPER_ALIGN(CONFIG_WSP_ENCODER_RES_NAND_SIZE) + RES_UPPER_ALIGN(CONFIG_WSP_DECODER_RES_NAND_SIZE), .flash_addr = WSP_ENCODER_RES_FLASH_ADDR},
    }, 
};


#define RES_CMD_FLASH_COPY_DONE     (1)


typedef struct {
    uint32_t cmd; // 消息标识
    uint32_t param1; // 消息参数
    uint32_t param2; // 消息参数
} msg_t;

typedef struct {
	uint32_t base;
	uint32_t total_size;
    // chunk_uint_t used_chunk;
    chunk_uint_t free_chunk;

    //记录共享内存中已记载哪些资源
    uint8_t usage_flag;

    res_fetch_mode_e mode;
} fetchbuf_t;

typedef struct {
    fetchbuf_t fetchbuf;
    XosEvent res_fetch_done;
} res_manager_t;

#define MSG_QUEUE_NUM   (10)
XOS_MSGQ_ALLOC(g_msg_queue, MSG_QUEUE_NUM, sizeof(msg_t));

static res_manager_t g_res_manager;

static XosThread res_manager_tcb;
static __attribute__((aligned(4))) uint8_t res_manager_stk[XCHAL_TOTAL_SA_SIZE + 0x600];


static XosMutex mutex_res_manager;

void _get_chunk_map(chunk_t **chunk, uint8_t *chunk_size);

void _printf_res_chunk(void)
{
    uint8_t index = 0;
    chunk_t *res_info = NULL;
    uint8_t size = 0;
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;

    _get_chunk_map(&res_info, &size);
    if(0 ==  size){
        return;
    }

    CLOGI("res chunk(mode:%d):", fetchbuf->mode);   
    for(index = 0; index < size; index ++){
        chunk_t *_info = &res_info[index];
        CLOGI("res type:0x%x offset:0x%x size:0x%x flash_addr:0x%x", _info->type, 
                _info->chunk_uint.offset, _info->chunk_uint.size, _info->chunk_uint.flash_addr);
    } 
}

void _printf_fetchbuf_info(void)
{
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;   
    CLOGI("fetchbuf base:0x%x size:0x%x free_chunk offset:0x%x free_chunk size:0x%x", fetchbuf->base, fetchbuf->total_size,
                fetchbuf->free_chunk.offset, fetchbuf->free_chunk.size);    
}

void _printf_chunk_uint_info(chunk_uint_t *chunk_uint)
{
    CLOGI("chunk uint info: offset-0x%x size-0x%x flashaddr-0x%x", chunk_uint->offset, chunk_uint->size, chunk_uint->flash_addr);
}

void _mode_set(res_fetch_mode_e mode)
{
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;

    fetchbuf->mode = mode;    
}

res_fetch_mode_e _mode_get(void)
{
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;

    return fetchbuf->mode;    
}

int chunk_uint_if_free(chunk_uint_t *chunk_uint)
{
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;
    chunk_uint_t *free_uint = &fetchbuf->free_chunk;

    //chunk_uint需被包含在free_chunk中
    if(chunk_uint->offset >= free_uint->offset && chunk_uint->size <= free_uint->size){
        return 1;
    }

    return 0;
}

int chunk_uint_if_used(chunk_uint_t *chunk_uint)
{
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;
    chunk_uint_t *free_uint = &fetchbuf->free_chunk;

    if(chunk_uint->offset >= free_uint->offset && chunk_uint->size <= free_uint->size){
        return 0;
    }

    return 1;
}

void _get_chunk_map(chunk_t **chunk, uint8_t *chunk_size)
{
    if(_mode_get() == XTTS_PREPOSITION_MODE){
        *chunk = &res_chunk_xtts_preposition[0];
        *chunk_size = sizeof(res_chunk_xtts_preposition)/sizeof(res_chunk_xtts_preposition[0]);
    }else if(_mode_get() == XTTS_POSTPOSITION_MODE){
        *chunk = &res_chunk_xtts_postposition[0];
        *chunk_size = sizeof(res_chunk_xtts_postposition)/sizeof(res_chunk_xtts_postposition[0]);        
    }else{
        CLOGE("[%s] err", __FUNCTION__);
        *chunk = NULL;
        *chunk_size = 0;
    }
}

int fetchbuf_init(uint32_t base, uint32_t size)
{
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;

    fetchbuf->base = base;
    fetchbuf->total_size = size;

    fetchbuf->free_chunk.size = fetchbuf->total_size;
    fetchbuf->free_chunk.offset = 0;
    // fetchbuf->used_chunk.size = 0;
    // fetchbuf->used_chunk.offset = 0;

    _printf_fetchbuf_info();

    return 0;
}

int fetchbuf_clear(void)
{
    CLOGD("[%s]", __FUNCTION__);

    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;
    fetchbuf->free_chunk.size = fetchbuf->total_size;
    fetchbuf->free_chunk.offset = 0;

    _printf_fetchbuf_info();

    return 0;
}

//使用约束：只支持将空闲内存块从首部或者尾部分配出去
int fetchbuf_malloc(chunk_uint_t *chunk_uint)
{
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;
    chunk_uint_t *free_uint = &fetchbuf->free_chunk;
    int ret = -1;

    CLOGD("[%s]", __FUNCTION__);
    _printf_fetchbuf_info();
    _printf_chunk_uint_info(chunk_uint);

    if(!chunk_uint_if_free(chunk_uint)){
        CLOGW("[%s] chunk uint not free", __FUNCTION__);
        ret = -1;
        goto _end;
    }

    //从free_uint前半部分配
    if(free_uint->offset == chunk_uint->offset && free_uint->size >= chunk_uint->size){
        free_uint->size -= chunk_uint->size;
        free_uint->offset = (free_uint->size == 0) ? (free_uint->offset = fetchbuf->total_size) : (free_uint->offset += chunk_uint->size);
        ret = 0;
        goto _end;
    }

    //从free_uint后半部分配
    if((chunk_uint->offset + chunk_uint->size) == (free_uint->offset + free_uint->size)
        && free_uint->size >= chunk_uint->size){
        free_uint->size -= chunk_uint->size;
        free_uint->offset = (free_uint->size == 0) ? (free_uint->offset = fetchbuf->total_size) : (free_uint->offset);
        ret = 0;
        goto _end;
    }

    CLOGW("[%s] Resources can only be requested from the header or the tail", __FUNCTION__);

_end:
    _printf_fetchbuf_info();
    return ret;
}


//使用约束：释放内存块需紧挨着空闲内存块的首部或者尾部
int fetchbuf_free(chunk_uint_t *chunk_uint)
{
    int ret = -1;
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;
    chunk_uint_t *free_uint = &fetchbuf->free_chunk;

    CLOGD("[%s]", __FUNCTION__);
    _printf_fetchbuf_info();
    _printf_chunk_uint_info(chunk_uint);

    if(!chunk_uint_if_used(chunk_uint)){
        CLOGW("[%s] chunk uint not used", __FUNCTION__);
        return -1;
    }

    // CLOGD("memset (0x%x 0x%x)", fetchbuf->base + chunk_uint->offset, chunk_uint->size);
    // memset((void *)(fetchbuf->base + chunk_uint->offset), 0xFF, chunk_uint->size);

    if(free_uint->size == 0){
        free_uint->offset = chunk_uint->offset;
        free_uint->size += chunk_uint->size;
        ret = 0;
        goto _end;
    }else{
        //释放内存块紧连着free_uint的首部
        if(chunk_uint->offset + chunk_uint->size == free_uint->offset){
            free_uint->offset -= chunk_uint->size;
            free_uint->size += chunk_uint->size;
            ret = 0;
            goto _end;
        }

        //释放内存块紧连着free_uint的尾部
        if(chunk_uint->offset == free_uint->offset + free_uint->size){
            free_uint->size += chunk_uint->size;
            ret = 0;
            goto _end;
        }
    }

    CLOGW("[%s]fetchbuf_free abnormal", __FUNCTION__);

_end:
    _printf_fetchbuf_info();
    return ret;
}

int fetchbuf_set_usage_flag(uint8_t mark)
{
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;

    CLOGD("[%s] mark:0x%x", __FUNCTION__, mark);

    xos_mutex_lock(&mutex_res_manager);
    fetchbuf->usage_flag |= mark;
    xos_mutex_unlock(&mutex_res_manager);

    return 0;
}

int fetchbuf_clear_usage_flag(uint8_t mark)
{
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;

    CLOGD("[%s] mark:0x%x", __FUNCTION__, mark);

    xos_mutex_lock(&mutex_res_manager);
    fetchbuf->usage_flag &= ~mark;
    xos_mutex_unlock(&mutex_res_manager);

    return 0;    
}

uint8_t fetchbuf_get_usage_flag()
{
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;

    return fetchbuf->usage_flag;  
}

void close_all_prefetching(void)
{
    CLOGD("[%s]", __FUNCTION__);

    int ret = disk_mem_clear_request(NULL, NULL);
    if(ret != 0){
        CLOGE("[%s] disk_mem_clear_request faild(%d)", __FUNCTION__, ret);
    }    

    // disk_mem_msg_t mem_msg;
    // memset((void *)&mem_msg, 0, sizeof(disk_mem_msg_t));

    // //通过该字段实现打断所有正在预加载的操作
    // mem_msg.reserved = 1;
    // //must do this
    // mem_msg.buf = 0x60000000;
    // int ret = disk_mem_request(&mem_msg, NULL, NULL);   
    // if(ret != 0){
    //     CLOGE("[%s] disk_mem_request faild(%d)", __FUNCTION__, ret);
    // }
} 

//TODO:这里存在风险，如果资源块的size一致会导致查找资源块类型出错! 
res_type_e _get_res_type(uint32_t size)
{
    res_type_e type = RES_NONE;
    chunk_t *res_info = NULL;
    uint8_t index = 0;
    uint8_t len = 0;

    _get_chunk_map(&res_info, &len);
    if(0 ==  len){
        CLOGW("[%s] faild mode", __FUNCTION__);
        return RES_NONE;
    }

    for(uint8_t index = 0; index < len; index ++){
        chunk_t *_info = &res_info[index];
        if(size == _info->chunk_uint.size){
            type = _info->type;
            break;
        }
    }

    CLOGD("[%s] size:0x%x type:0x%x", __FUNCTION__, size, type);

    return type;
}

void _prefetch_done_handler(uint32_t buf_addr, uint32_t flash_addr, uint32_t size)
{
    msg_t msg;
    res_type_e res_type;
    XosEvent *event = &g_res_manager.res_fetch_done;

    memset((void *)&msg, 0, sizeof(msg_t));

    CLOGD("[%s] buf_addr:0x%x flash_addr:0x%x size:0x%x", __FUNCTION__, buf_addr, flash_addr, size);

    res_type = _get_res_type(size);
    if(RES_NONE == res_type){
        CLOGE("[%s] (size:0x%x)not found res_type", res_type);
        return;
    }

    // fetchbuf_set_usage_flag((uint8_t)res_type);
    xos_event_set(event, (uint32_t)res_type);

    // CLOGD("res(0x%x) crc:0x%x", res_type, crc32_calc((void *)buf_addr, size, 0));

    msg.cmd = RES_CMD_FLASH_COPY_DONE;
    msg.param1 = (uint32_t)res_type;

    int ret = xos_msgq_put(g_msg_queue, (uint32_t *)&msg);
    if(XOS_OK != ret) {
        CLOGE("g_msg_queue put fail");
    }
}

void dis_mem_cb(disk_mem_msg_t *msg, void *data)
{
    if(1 == msg->err){
        //预加载被打断        
        res_type_e res_type;
        XosEvent *event = &g_res_manager.res_fetch_done;
        
        res_type = _get_res_type(msg->size);
        if(RES_NONE == res_type){
            CLOGE("[%s] (size:0x%x)not found res_type", res_type);
            return;
        }

        CLOGI("[%s] res(0x%x) fetch abort", __FUNCTION__, res_type);

        xos_event_set(event, (uint32_t)res_type);
        return;
    }

    _prefetch_done_handler(msg->buf, msg->nand_addr, msg->size);
}

int _prefetch_chunk_uint(uint32_t buf_addr, uint32_t flash_addr, uint32_t size)
{
    CLOGD("[%s] buf_addr:0x%x flash_addr:0x%x size:0x%x", __FUNCTION__, buf_addr, flash_addr, size);

    dcache_clean_range((unsigned long)buf_addr, (unsigned long)(buf_addr + size));

    // disk_mem_msg_t mem_msg;
    // memset((void *)&mem_msg, 0, sizeof(disk_mem_msg_t));
    // mem_msg.nand_addr = flash_addr;
    // mem_msg.buf = buf_addr;
    // mem_msg.size = size;
    // disk_mem_request(&mem_msg, dis_mem_cb, NULL);
    int ret = disk_mem_read_request((void *)buf_addr, (void *)flash_addr, size, dis_mem_cb, NULL);
    if(ret != 0){
        CLOGE("[%s] disk_mem_read_request(%d)", __FUNCTION__, ret);
    }
    return 0;
}

int res_manager_mode_set(res_fetch_mode_e mode)
{
    CLOGD("[%s] res_manager_mode_set mode:%d", __FUNCTION__, mode);
    _mode_set(mode);

    return 0;
}

int prefetch_chunk_uint(chunk_uint_t *chunk_uint)
{
    int ret = 0;
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;
    uint32_t buf_addr = fetchbuf->base + chunk_uint->offset;
    uint32_t flash_addr =  chunk_uint->flash_addr;
    uint32_t size = chunk_uint->size;

    //update fetchbuf
    ret = fetchbuf_malloc(chunk_uint);
    if(ret){
        return ret;
    }

    _prefetch_chunk_uint(buf_addr, flash_addr, size);

    return 0;
}

int get_res_chunk_info(res_type_e res, chunk_t **chunk)
{
    uint8_t size = 0;
    uint8_t index = 0;
    chunk_t *res_info = NULL;

    CLOGD("[%s] type:0x%x", __FUNCTION__, res);

    _get_chunk_map(&res_info, &size);
    if(0 ==  size){
        CLOGW("[%s] faild mode", __FUNCTION__);
        return RES_NONE;
    }

    for(index = 0; index < size; index ++){
        chunk_t *_info = &res_info[index];
        if(res == _info->type){
            *chunk = _info;
            break;
        }
    }

    if(index == size){
        CLOGW("[%s] res(0x%x) not found !", __FUNCTION__, res);
        return -1;
    }

    return 0;
}

int32_t res_manager_task(void * arg, int32_t unused);
int res_manager_init(res_manager_config_t *cfg)
{
    int ret = 0;
    uint32_t base = cfg->buf_base;
    uint32_t size = cfg->buf_len;
    XosEvent *event = &g_res_manager.res_fetch_done;

    //默认模式
    _mode_set(XTTS_PREPOSITION_MODE);

    fetchbuf_init(base, size);

    _printf_res_chunk();

    disk_mem_init();

    xos_event_create(event, OCR_TOTAL | XTTS_TOTAL | TRANS_TOTAL | WSP_TOTAL, 0);

    ret = xos_mutex_create(&mutex_res_manager, XOS_MUTEX_WAIT_PRIORITY, 0);

    ret = xos_thread_create(&res_manager_tcb, 0, res_manager_task, 0
        , "res_manager", res_manager_stk, sizeof(res_manager_stk), TASK_PRIO_NORMAL, NULL, 0);   
	if (ret != 0) {
		CLOGE("res manager create task failed, err:%d", ret);
		return ret;
	}

    return 0;
}

//强制加载，不考虑空间空间占用情况
//TODO：资源A—PART1已加载，资源A-PART2未启动加载。该场景下还是重新加载整个资源A
int res_manager_load(res_type_e res)
{
    chunk_t *chunk;
    XosEvent *event = &g_res_manager.res_fetch_done;

    CLOGD("[%s] type:0x%x", __FUNCTION__, res);

    //clear flag
    fetchbuf_clear_usage_flag(0xff);

    //clear status
    fetchbuf_clear();

    //clear event all
    xos_event_clear(event, 0xff);

#if CONFIG_PREFETCH_MANAGER
    res_manager_prefetch(res);
#endif
    return 0;
}

int res_manager_fetch(res_type_e res, res_fetch_info_t *info)
{
    chunk_t *chunk;
    int32_t ret = 0;
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;
    uint8_t mark = (uint8_t)res;
    XosEvent *event = &g_res_manager.res_fetch_done;

    CLOGD("[%s] type:0x%x usage_flag:0x%x", __FUNCTION__, res, fetchbuf->usage_flag);

    if((fetchbuf->usage_flag & mark) == mark){
        //已加载或者已启动预加载

        // xos_event_clear(event, mark);
    }else{
        //资源未加载完整，则进行强制加载，并等待加载完毕
        
        //无论是否有正在预加载的操作，都通知AP清除预加载队列
        close_all_prefetching();

        res_manager_load(res);

        // xos_event_clear(event, mark);
    }

    ret = xos_event_wait_all_timeout(event, mark, xos_msecs_to_cycles(FETCH_TIMEOUT_MS));
    if(ret != XOS_OK){
        CLOGE("[%s] event wait(0x%x) faild(%d)", __FUNCTION__, mark, ret);
        return -1;
    }

    xos_event_clear(event, mark);

    if((fetchbuf->usage_flag & mark) != mark){
        //加载被打断
        CLOGE("[%s] fetch res(0x%x) faild (usage_flag 0x%x)", __FUNCTION__, res, fetchbuf->usage_flag);
        return -1;
    }

    get_res_chunk_info(res, &chunk);
    info->type = res;
    info->ram_addr = fetchbuf->base + chunk->chunk_uint.offset;
    info->size = chunk->chunk_uint.size;


    return ret;
}

int res_manager_prefetch(res_type_e res)
{
    chunk_t *chunk;
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;
    XosEvent *event = &g_res_manager.res_fetch_done;
    uint8_t mark = (uint8_t)res;

    CLOGD("[%s] type:0x%x", __FUNCTION__, res);

    if((fetchbuf->usage_flag & mark) == mark){
        //该资源已加载在共享内存中
        return -2;
    }
    
    //获取该资源的内存块信息
    get_res_chunk_info(res, &chunk);

    //预加载该资源
    int ret = prefetch_chunk_uint(&chunk->chunk_uint);
    if(ret){
        return ret;
    }

    fetchbuf_set_usage_flag((uint8_t)res);
    xos_event_clear(event, res);

    return 0;
}

int res_manager_release_all(void)
{
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;
    XosEvent *event = &g_res_manager.res_fetch_done;
    //clear flag
    fetchbuf_clear_usage_flag(0xff);

    //clear status
    fetchbuf_clear();

    //clear event all
    xos_event_clear(event, 0xff);

    return 0;
}

int res_manager_break_prefetch(res_type_e res)
{
    chunk_t *chunk;
    XosEvent *event = &g_res_manager.res_fetch_done;

    get_res_chunk_info(res, &chunk);
    
    disk_mem_read_request_stop_by_size(NULL, NULL, chunk->chunk_uint.size);

    xos_event_set(event, (uint32_t)res);

    return 0;
}

int res_manager_release(res_type_e res)
{
    chunk_t *chunk;
    fetchbuf_t *fetchbuf = &g_res_manager.fetchbuf;
    uint8_t mark = (uint8_t)res;
    XosEvent *event = &g_res_manager.res_fetch_done;

    CLOGD("[%s] type:0x%x", __FUNCTION__, res);

    if((fetchbuf->usage_flag & mark) != mark){
        return -1;
    }    

    

    get_res_chunk_info(res, &chunk);

    fetchbuf_clear_usage_flag(mark);

    xos_event_clear(event, mark);

    res_manager_break_prefetch(res);

    int ret = fetchbuf_free(&chunk->chunk_uint);
    if(ret){
        return ret;
    }

    return 0;
}

int32_t res_manager_task(void * arg, int32_t unused)
{
    msg_t msg;

    int ret = xos_msgq_create(g_msg_queue, MSG_QUEUE_NUM, sizeof(msg_t), 0);
    if(ret != XOS_OK){
        CLOGE("[%s] msg create faild", __FUNCTION__);
    }

    CLOGI("res_manager_task start");

    while (XOS_OK == xos_msgq_get(g_msg_queue, (uint32_t *)&msg)) {
        switch(msg.cmd){
            case RES_CMD_FLASH_COPY_DONE:
            {
                // uint8_t mark = (uint8_t)msg.param1;
                // fetchbuf_set_usage_flag(mark);
                
                break;
            }
            default:
                break;
        }
    }

    return 0;
}

