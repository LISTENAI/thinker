#ifndef __CSK_STREAM_TASK_HEADER__
#define __CSK_STREAM_TASK_HEADER__

#include "appinc.h"

#define C2A_PSRAM_OFFSET (0x30000000)

#define AUS_PLY_CELL_SIZE        2       // bytes, 16bit
#define AUS_PLY_CHANNELS 		 2       // channels
#define AUS_PLY_FRAME_SIZE 		 480     // samples/frame, �����48K�����룬���Դ���16K��32K����Ƶ
#define AUS_PLY_FRAMES           2      // frame count
#define AUS_PLY_FRAME_BYTES      (AUS_PLY_CELL_SIZE * AUS_PLY_CHANNELS * AUS_PLY_FRAME_SIZE)
#define AUS_PLY_BUF_BYTES        (AUS_PLY_FRAME_BYTES * AUS_PLY_FRAMES)

typedef uint8_t a2c_block_t[AUS_PLY_FRAME_BYTES];

typedef struct {
	XosMsgQueue *queue;
	a2c_block_t *buf;
	uint32_t cnt;
	uint32_t pos;
} a2c_frame_t;


#define AUS_REC_CELL_SIZE        2      // bytes, 16bit
#define AUS_REC_CHANNELS 		 1      // channels
// #define AUS_REC_FRAME_SIZE       256 	//samples/frame, 16K
#define AUS_REC_FRAMES           15 	//frame count
#define AUS_REC_FRAME_BYTES      (AUS_REC_CELL_SIZE * AUS_REC_CHANNELS * CONFIG_MIC_ADC_BLK_PER_SAMPS)
#define AUS_REC_BUF_BYTES        (AUS_REC_FRAME_BYTES * AUS_REC_FRAMES)

#define QUEUE_FULL 		(1)
#define QUEUE_EMPETY 	(-1)


typedef uint8_t c2a_block_t[AUS_REC_FRAME_BYTES];

typedef struct {
	XosMsgQueue *queue;
	c2a_block_t *buf;
	uint32_t cnt;
	uint32_t pos;
} c2a_frame_t;

void aus_stream_init(void);
void ics_remote_sync(void);
int32_t ics_a2c_task(void *arg, int32_t wake);
int32_t ics_c2a_task(void *arg, int32_t wake);

/*
*c2a
*/
void c2a_producer_frame_put(uint32_t addr);
int c2a_producer_frame_get(void **frame_addr);
void c2a_producer_frame_send(uint32_t addr,uint32_t len);

/*
*a2c
*/
int a2c_consumer_frame_get(uint32_t *frame_addr);
void a2c_consumer_frame_put(uint32_t addr,uint32_t len);
void a2c_consumer_empty_frame_send(uint32_t addr,uint32_t len);

#endif//__CSK_STREAM_TASK_HEADER__
