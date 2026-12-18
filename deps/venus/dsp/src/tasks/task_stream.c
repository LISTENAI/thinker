#include "task_stream.h"
#include "spk.h"
#include "mic.h"

#ifndef RPC_SERVER_EP_5
#define RPC_SERVER_EP_5 5
#endif

static ICStream ics_a2c_obj, ics_c2a_obj;
ICStream *ics_a2c_inst, *ics_c2a_inst;

static void urpc_record_init(void);
static c2a_block_t ATALSECT(".share_sram.bss", 32) ics_c2a_buf[AUS_REC_FRAMES];


static a2c_block_t ATALSECT(".share_sram.bss", 32) ics_a2c_buf[AUS_PLY_FRAMES];

static uint32_t c2a_share_addr_start;
static uint32_t c2a_share_addr_end;

static uint32_t a2c_share_addr_start;
static uint32_t a2c_share_addr_end;

/*
* c2a record 
*/
c2a_frame_t c2a_mgr = {.cnt = sizeof(ics_c2a_buf) / sizeof(ics_c2a_buf[0]), .pos = 0, .buf = &ics_c2a_buf[0]};
XOS_MSGQ_ALLOC(c2a_queue, AUS_REC_FRAMES, sizeof(void *));

/*
* a2c play 
*/
a2c_frame_t a2c_mgr = {.cnt = sizeof(ics_a2c_buf) / sizeof(ics_a2c_buf[0]), .pos = 0, .buf = &ics_a2c_buf[0]};
XOS_MSGQ_ALLOC(a2c_queue, AUS_PLY_FRAMES, sizeof(void *));

void aus_stream_init(void)
{
    // ic-streams for audio record and playback between ap and cp
    ICStream_Config ics_a2c_conf = {
        .cellSize = AUS_PLY_CELL_SIZE,
        .channelCount = AUS_PLY_CHANNELS,
        .sampleCountPerFrame = AUS_PLY_FRAME_SIZE,
        .frameCount_In = 1,
        .frameCount_Out = 1,
        .frameCount_InternalBuf = AUS_PLY_FRAMES
    };
    ics_a2c_inst = ICStream_ctor(&ics_a2c_obj, &ics_a2c_conf, ap2cp_play_stream_id, ics_a2c_buf, AUS_PLY_BUF_BYTES
        , ICSTREAM_MODE_CONSUMER);
    ASSERT(ics_a2c_inst, "ICStream_ctor");
	
    ICStream_Config ics_c2a_conf = {
        .cellSize = AUS_REC_CELL_SIZE,
        .channelCount = AUS_REC_CHANNELS,
        .sampleCountPerFrame = CONFIG_MIC_ADC_BLK_PER_SAMPS,
        .frameCount_In = 1,
        .frameCount_Out = 1,
        .frameCount_InternalBuf = AUS_REC_FRAMES
    };
    ics_c2a_inst = ICStream_ctor(&ics_c2a_obj, &ics_c2a_conf, cp2ap_record_stream_id, ics_c2a_buf, AUS_REC_BUF_BYTES
        , ICSTREAM_MODE_PRODUCER);
    ASSERT(ics_c2a_inst, "ICStream_ctor");
	
	/*
	* c2a record 
	*/
	
	int32_t ret = xos_msgq_create(c2a_queue, AUS_REC_FRAMES, sizeof(void *), 0);
	ASSERT(XOS_OK == ret, "xos_msgq_create");
	
	c2a_mgr.queue = c2a_queue;
	for(int i=0;i<c2a_mgr.cnt;i++){
		c2a_block_t *addr = &c2a_mgr.buf[c2a_mgr.pos++ % c2a_mgr.cnt];
		if(!xos_msgq_full(c2a_mgr.queue)){
			ret = xos_msgq_put(c2a_mgr.queue, (uint32_t *)&addr);
			ASSERT(XOS_OK == ret, "xos_msgq_put(%d)", ret);
		}
	}
	c2a_share_addr_start = (uint32_t)&c2a_mgr.buf[0];
	c2a_share_addr_end = (uint32_t)&c2a_mgr.buf[c2a_mgr.cnt -1];
	CLOGI("c2a_share_addr_start = %0x c2a_share_addr_end = %0x",c2a_share_addr_start,c2a_share_addr_end);

	/*
	* a2c play 
	*/
	ret = xos_msgq_create(a2c_queue, AUS_PLY_FRAMES, sizeof(void *), 0);
	ASSERT(XOS_OK == ret, "xos_msgq_create");
	
	a2c_mgr.queue = a2c_queue;
		
	a2c_share_addr_start = (uint32_t)&a2c_mgr.buf[0];
	a2c_share_addr_end = (uint32_t)&a2c_mgr.buf[a2c_mgr.cnt -1];
	CLOGI("a2c_share_addr_start = %0x a2c_share_addr_end = %0x",a2c_share_addr_start,a2c_share_addr_end);
	
}

void ics_remote_sync(void)
{
    // 后台rpc任务运行: IC_Service远程发布共享对象. 对象级的核间同步, 以确认对端已经就绪.
    ICStream_Consumer_syncWithProducer(ics_a2c_inst);
    ICStream_Producer_syncWithConsumer(ics_c2a_inst);
	for(int i=0;i<a2c_mgr.cnt;i++){
		a2c_block_t *addr = &a2c_mgr.buf[a2c_mgr.pos++ % a2c_mgr.cnt];
		a2c_consumer_empty_frame_send((uint32_t)addr,AUS_PLY_FRAME_BYTES);
	}
}

/*
* c2a record
*/
int c2a_producer_frame_get(void **frame_addr)
{
	int32_t ret = 0;	
	void *c2a_frame = NULL;
	
	if(xos_msgq_empty(c2a_mgr.queue)){
		ret = QUEUE_EMPETY;
	}else{
		int32_t ret = xos_msgq_get(c2a_mgr.queue, (uint32_t *)&c2a_frame);
		ASSERT(XOS_OK == ret, "xos_msgq_get");
		*frame_addr = c2a_frame;
		ret = XOS_OK;
	}
	return ret;
}

void c2a_producer_frame_put(uint32_t addr)
{
	int32_t ret = 0;
	if(xos_msgq_full(c2a_mgr.queue)){
		ret = 1;
		ASSERT(XOS_OK == ret,"c2a_producer_frame_put failed");
	}else{
		if((addr >= c2a_share_addr_start ) && (addr <= c2a_share_addr_end)){
			ret = xos_msgq_put(c2a_mgr.queue, (uint32_t *)&addr);
			ASSERT(XOS_OK == ret, "xos_msgq_put");
		}else{
			ret = 1;
			ASSERT(XOS_OK == ret, "a2c_addr_err");
		}
	}
}

void c2a_producer_frame_send(uint32_t addr,uint32_t len)
{
	urpc_frame frame;
	frame.header.eps = CONFIG_URPC_EP_RECORD;
	frame.rpc.src_id = 1;
	frame.rpc.dst_id = 1;

	memcpy(&frame.rpc.payload[0], &addr, sizeof(uint32_t));
	memcpy(&frame.rpc.payload[4], &len, sizeof(uint32_t));
	xthal_dcache_region_writeback((void *)addr, len);
	#pragma flush_memory
	
	urpc_server_stub *_stub = urpc_mbox_get_server_stub();
	int8_t ret = urpc_send_async_server(_stub, &frame);
    ASSERT(URPC_SUCCESS == ret, "urpc_send_async_server(%d)", ret);
}

int32_t ics_c2a_task(void *arg, int32_t wake)    // record -> aus_rec_frm -> ics_c2a_frm
{
    xos_event_wait_all(arg, EVT_RPC_RDY);
    xos_event_set_and_wait(arg, EVT_C2A_RDY, EVT_SYS_RDY);
#if CONFIG_ONLY_RECORD
	urpc_record_init();
#endif
	int32_t ret = -1;
	fifo_block_t *mic_recv;
	c2a_frame_t *c2a_frame = NULL;
	int cnt = 0;
    while (true) {
		ret = xos_msgq_get(ADC_mgr.queue, (uint32_t *)&mic_recv);
		if (c2a_producer_frame_get((void **)&c2a_frame) < 0){
			cnt++;
			CLOGW("drop(%d) mic frames,ret=%d", cnt,ret);
		}
		else {
			memcpy(c2a_frame, mic_recv, AUS_REC_FRAME_BYTES);
			c2a_producer_frame_send((uint32_t)c2a_frame,AUS_REC_FRAME_BYTES);

		}
		// xos_thread_sleep_msec(1000);
	}

    xos_thread_delete(XOS_THREAD_SELF);
    return 0;
}


/*
* a2c play 
*/
int a2c_consumer_frame_get(uint32_t *frame_addr)
{
	uint32_t a2c_frame = 0;
	int32_t ret = xos_msgq_get(a2c_mgr.queue, (uint32_t *)&a2c_frame);
	ASSERT(XOS_OK == ret, "xos_msgq_get");
	*frame_addr = a2c_frame;

	return ret;
}

void a2c_consumer_frame_put(uint32_t addr,uint32_t len)
{
	int32_t ret = 0;
	if(xos_msgq_full(a2c_mgr.queue)){
		ret = 1;
		ASSERT(XOS_OK == ret,"c2a_producer_frame_put failed");
	}else{
		if((addr >= a2c_share_addr_start ) && (addr <= a2c_share_addr_end)){
			
			xthal_dcache_region_invalidate((void *)addr, len);
			#pragma flush_memory
			
			ret = xos_msgq_put(a2c_mgr.queue, (uint32_t *)&addr);
			ASSERT(XOS_OK == ret, "xos_msgq_put");

		}else{
			ret = 1;
			ASSERT(XOS_OK == ret, "a2c_addr_err");
		}
	}
}

void a2c_consumer_empty_frame_send(uint32_t addr,uint32_t len)
{
	urpc_frame frame;
	frame.header.eps = CONFIG_URPC_EP_RECORD;
	frame.rpc.src_id = 2;
	frame.rpc.dst_id = 2;
	// frame.rpc.shobj.addr = addr;
	// frame.rpc.shobj.size = len;
	// frame.rpc.shobj.oid = 1;
	
	//CLOGI("a2c frame_addr = %p frame_size = %d",addr,len);

	urpc_server_stub *_stub = urpc_mbox_get_server_stub();
	int8_t ret = urpc_send_async_server(_stub, &frame);
    ASSERT(URPC_SUCCESS == ret, "urpc_send_async_server(%d)", ret);
}

void a2c_producer_frame(urpc_frame *frame)
{
	uint32_t addr = 0;
	
	memcpy(&addr,&frame->rpc.payload[0],sizeof(uint32_t));
	c2a_producer_frame_put(addr);
}
#if CONFIG_ONLY_RECORD
static void
Urpc6_err_handle(urpc_frame* frame)
{
	CLOGE("_ICStream_err_handle");
}

void a2c_consumer_frame(urpc_frame *frame)
{
	uint32_t addr = frame->rpc.payload[0];
	uint32_t frame_size = frame->rpc.payload[0];

	a2c_consumer_frame_put(addr,frame_size);
}
static urpc_handle rpc_ep_handles[] = {
    [0] = {.desc = URPC_DESC("ep6.0"), .flag = URPC_FLAG_ASYNC, .handler = Urpc6_err_handle},
    [1] = {.desc = URPC_DESC("ep6.1"), .flag = URPC_FLAG_ASYNC, .handler = a2c_producer_frame},
    [2] = {.desc = URPC_DESC("ep6.2"), .flag = URPC_FLAG_ASYNC, .handler = a2c_consumer_frame},
};
#define ARRSIZE(arr)            (sizeof(arr) / sizeof(arr[0]))
static void urpc_record_init(void)
{
    RPC_Server_eps[CONFIG_URPC_EP_RECORD].handles = rpc_ep_handles;
    RPC_Server_eps[CONFIG_URPC_EP_RECORD].handles_cnt =ARRSIZE(rpc_ep_handles);

}
#endif

int32_t ics_a2c_task(void *arg, int32_t wake)    // ics_a2c_frm -> aus_ply_frm -> play
{
    xos_event_wait_all(arg, EVT_RPC_RDY);
    xos_event_set_and_wait(arg, EVT_A2C_RDY, EVT_SYS_RDY);

    while (true) {
        ICStream_Consumer_fetchRemote(ics_a2c_inst);
        bool empty = ICStream_Consumer_isEmpty(ics_a2c_inst);
        ICStream_Consumer_waitFrame(ics_a2c_inst);
        if (empty) ICStream_Consumer_fetchRemote(ics_a2c_inst);

        void *ics_a2c_frm = NULL;
        int ret = ICStream_Consumer_acquireFrame(ics_a2c_inst, &ics_a2c_frm);
        ASSERT(IC_OK == ret, "ics_consumer_acquire_frame(%d)", ret);

        send_audio_to_playqueue((uint32_t *)ics_a2c_frm, -1);

        ret = ICStream_Consumer_releaseFrame(ics_a2c_inst, ics_a2c_frm);
        ASSERT(IC_OK == ret, "ICStream_Consumer_releaseFrame(%d)", ret);

        ret = ICStream_Consumer_commitRemote(ics_a2c_inst);
        ASSERT(IC_OK == ret, "ICStream_Consumer_commitRemote(%d)", ret);
    }

    xos_thread_delete(XOS_THREAD_SELF);
    return 0;
}
