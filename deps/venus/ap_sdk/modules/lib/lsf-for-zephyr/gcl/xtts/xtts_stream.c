/*
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/logging/log.h>
#include <zephyr/kernel.h>
LOG_MODULE_REGISTER(xtts, CONFIG_LOG_DEFAULT_LEVEL);

#include "ic_proxy.h"
#include "ic_stream.h"
#include "rpc_client.h"
#include "xtts_stream.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// observer ------------------------------------------------
// 只需要通知producer端: 接收consumer端的open/close事件

// 状态 ------------------------------------------------

enum XTTSSTREAM_STATE {
	XTTSSTREAM_STATE_NO_INIT = 0, // 未初始化状态
	XTTSSTREAM_STATE_IDLE,	      // 会话空闲
	XTTSSTREAM_STATE_PREPARE,     // 会话起头
	XTTSSTREAM_STATE_NORMAL,      // 正常数据中
};

// 帧类型 ------------------------------------------------

#define XTTSSTREAM_PATTERN_BEGIN_OF_STREAM (0x7b)
#define XTTSSTREAM_PATTERN_END_OF_STREAM   (0x5a)

// utils ------------------------------------------------

typedef struct {
	ICStream *ic_stream_handle;
	int is_consumer_open;
	enum XTTSSTREAM_STATE state;
	XttsStream_SignalEvent_t user_cb;
	void *user_arg;
} xtts_stream_handle_t;

static int XttsStream_checkFrameType(void *pFrame, int *out_frameType);

// API ------------------------------------------------

XttsStream XttsStream_ctor()
{
	xtts_stream_handle_t *xtts_stream = k_malloc(sizeof(xtts_stream_handle_t));
	if (!xtts_stream) {
		return NULL;
	}
	xtts_stream->ic_stream_handle = k_malloc(sizeof(ICStream));
	if (!xtts_stream->ic_stream_handle) {
		return NULL;
	}

	xtts_stream->ic_stream_handle =
		IC_Proxy_getRemoteICStream(xtts_stream->ic_stream_handle, cp2ap_xtts_stream_id);
	ICStream_Consumer_syncWithProducer(xtts_stream->ic_stream_handle);

	LOG_DBG("[XttsStream::api] XttsStream_ctor\r\n");

	xtts_stream->is_consumer_open = 0;
	xtts_stream->state = XTTSSTREAM_STATE_IDLE;

	return (XttsStream)xtts_stream;
}

int32_t XttsStream_register(XttsStream self, XttsStream_SignalEvent_t cb_event, void *user_data)
{
	xtts_stream_handle_t *xtts_stream = self;
	// 记录 监听回调, 以便对端变化及时获知
	LOG_DBG("[XttsStream::api] XttsStream_register\r\n");

	xtts_stream->user_cb = cb_event;
	xtts_stream->user_arg = user_data;

	return XTTSSTREAM_OK;
}

int32_t XttsStream_open(XttsStream self)
{
	xtts_stream_handle_t *xtts_stream = self;

	LOG_DBG("[XttsStream::api] XttsStream_open\r\n");

	// consumer端: 标记设置 open
	xtts_stream->is_consumer_open = 1;

	// open事件, 通知给producer端cb
	if (NULL != xtts_stream->user_cb) {
		xtts_stream->user_cb(XTTSSTREAM_EVENT_CONSUMER_OPEN, 0, xtts_stream->user_arg);
	}

	return 0;
}

int32_t XttsStream_close(XttsStream self)
{
	xtts_stream_handle_t *xtts_stream = self;

	LOG_DBG("[XttsStream::api] XttsStream_close\r\n");

	// consumer端: 标记设置 close
	xtts_stream->is_consumer_open = 0;

	// close事件, 通知给producer端cb
	if (NULL != xtts_stream->user_cb) {
		xtts_stream->user_cb(XTTSSTREAM_EVENT_CONSUMER_CLOSE, 0, xtts_stream->user_arg);
	}

	return 0;
}

// TODO 传出参数 void **out_frame
static void icstream_wait_frame(ICStream *ic_stream, void **out_frame)
{
	int ret;

	// 获取最新的共享状态
	ICStream_Consumer_fetchRemote(ic_stream);

	// 先检查是否有数据帧
	if (ICStream_Consumer_isEmpty(ic_stream)) {
		// 等待数据帧出现, 如果已经有, 则立即返回, 否则阻塞等待让出调度
		// TODO: 通信机制出错码
		ICStream_Consumer_waitFrame(ic_stream);

		// 再获取最新的共享状态
		ICStream_Consumer_fetchRemote(ic_stream);
	} else {
		// 就算内存先看见指针更新, 还是要等对端通知, 以保持流程同步
		ICStream_Consumer_waitFrame(ic_stream);
	}
	// 失败则返回出错码, 无关远程
	ret = ICStream_Consumer_acquireFrame(ic_stream, out_frame);
	__ASSERT(IC_OK == ret, "");

	return;
}

// TODO 传出参数 void **out_frame
static void icstream_free_frame(ICStream *ic_stream, void *frame)
{
	int ret;

	// 失败则返回出错码, 无关远程
	ret = ICStream_Consumer_releaseFrame(ic_stream, frame);
	__ASSERT(IC_OK == ret, "");

	// 发布最新状态至共享, 通信机制出错码
	ret = ICStream_Consumer_commitRemote(ic_stream);
	__ASSERT(IC_OK == ret, "");

	return;
}

int32_t XttsStream_Consumer_acquireFrame(XttsStream self, void **out_frame, int *out_frameType)
{
	xtts_stream_handle_t *xtts_stream = self;
	int frameType;
	icstream_wait_frame(xtts_stream->ic_stream_handle, out_frame);
	XttsStream_checkFrameType(*out_frame, &frameType);
	*out_frameType = frameType;
	if (frameType == XTTSSTREAM_FRAMETYPE_END_OF_STREAM) {
		xtts_stream->state = XTTSSTREAM_STATE_PREPARE;
	} else if (frameType == XTTSSTREAM_FRAMETYPE_BEGIN_OF_STREAM) {
		xtts_stream->state = XTTSSTREAM_STATE_PREPARE;
	} else {
		xtts_stream->state = XTTSSTREAM_STATE_NORMAL;
		return xtts_stream->ic_stream_handle->share->fifoUnitCountPerFrame;
	}
	return 0;
}

int32_t XttsStream_Consumer_releaseFrame(XttsStream self, void *frame)
{
	xtts_stream_handle_t *xtts_stream = self;
	icstream_free_frame(xtts_stream->ic_stream_handle, frame);
	return 0;
}

// BOS/DATA/EOS
static int XttsStream_checkFrameType(void *pFrame, int *out_frameType)
{
	bool bos_found = true;
	bool eos_found = true;

	LOG_DBG("[XttsStream] XttsStream_checkFrameType\r\n");

	// 尝试查找BOS标记
	uint8_t *pUint8 = (uint8_t *)pFrame;
	for (int i = 0; i < 8; ++i) {
		if (pUint8[i] != XTTSSTREAM_PATTERN_BEGIN_OF_STREAM) {
			bos_found = false;
			break;
		}
	}
	if (bos_found) {
		*out_frameType = XTTSSTREAM_FRAMETYPE_BEGIN_OF_STREAM;
		LOG_DBG("[XttsStream] type: BOS\r\n");
		return 0;
	}

	// 尝试查找EOS标记
	pUint8 = (uint8_t *)pFrame;
	for (int i = 0; i < 8; ++i) {
		if (pUint8[i] != XTTSSTREAM_PATTERN_END_OF_STREAM) {
			eos_found = false;
			break;
		}
	}
	if (eos_found) {
		*out_frameType = XTTSSTREAM_FRAMETYPE_END_OF_STREAM;
		LOG_DBG("[XttsStream] type: EOS\r\n");
		return 0;
	}

	// 只能是DATA帧
	*out_frameType = XTTSSTREAM_FRAMETYPE_NORMAL;
	LOG_DBG("[XttsStream] type: NORMAL\r\n");

	return 0;
}
