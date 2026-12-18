#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <zephyr/kernel.h>
#include "gcl_scanocr_stream.h"
#include "urpc_api.h"
#include "rpc_client.h"
#include "ic_stream.h"
#include "ic_proxy.h"

#define SCANSTREAM_PATTERN_BEGIN_OF_STREAM  (0x7b)
#define SCANSTREAM_PATTERN_END_OF_STREAM    (0x5a)

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(scanocr_stream, CONFIG_LOG_DEFAULT_LEVEL);

typedef struct {
    ICStream ic_stream_adjust;
    ICStream *p_ic_stream;
    ICStream ic_stream;
} ocr_stream_handler_t;

ocr_stream_handler_t g_ocr_stream_handler;

int ocr_stream_check_frametype(void *pFrame, int *out_frameType)
{
    bool bos_found = true;
    bool eos_found = true;

    LOG_DBG("ScanStream_checkFrameType\r\n");

    // 尝试查找BOS标记
    uint8_t *pUint8 = (uint8_t *) pFrame;
    for (int i = 0; i < 8; ++i) {
        if (pUint8[i] != SCANSTREAM_PATTERN_BEGIN_OF_STREAM) {
            bos_found = false;
            break;
        }
    }
    if (bos_found) {
        *out_frameType = SCANSTREAM_FRAMETYPE_BEGIN_OF_STREAM;
        LOG_DBG("[ScanStream] type: BOS\r\n");
        return 0;
    }

    // 尝试查找EOS标记
    pUint8 = (uint8_t *) pFrame;
    for (int i = 0; i < 8; ++i) {
        if (pUint8[i] != SCANSTREAM_PATTERN_END_OF_STREAM) {
            eos_found = false;
            break;
        }
    }
    if (eos_found) {
        *out_frameType = SCANSTREAM_FRAMETYPE_END_OF_STREAM;
        LOG_DBG("[ScanStream] type: EOS\r\n");
        return 0;
    }

    // 只能是DATA帧
    *out_frameType = SCANSTREAM_FRAMETYPE_NORMAL;
    LOG_DBG("[ScanStream] type: NORMAL\r\n");

    return 0;
}

int ocr_stream_acquire_frame(void **frame)
{
    int ret;

    // 获取最新的共享状态
    ICStream_Consumer_fetchRemote(g_ocr_stream_handler.p_ic_stream);

    // 先检查是否有数据帧
    if (ICStream_Consumer_isEmpty(g_ocr_stream_handler.p_ic_stream)) {
        // 等待数据帧出现, 如果已经有, 则立即返回, 否则阻塞等待让出调度
        // TODO: 通信机制出错码
        ICStream_Consumer_waitFrame(g_ocr_stream_handler.p_ic_stream);

        // 再获取最新的共享状态
        ICStream_Consumer_fetchRemote(g_ocr_stream_handler.p_ic_stream);
    }
    else {
        // 就算内存先看见指针更新, 还是要等对端通知, 以保持流程同步
        ICStream_Consumer_waitFrame(g_ocr_stream_handler.p_ic_stream);
    }
    // 失败则返回出错码, 无关远程
    ret = ICStream_Consumer_acquireFrame(g_ocr_stream_handler.p_ic_stream, frame);
    if(ret != IC_OK){
        LOG_ERR("[%s %d]acquireFrame faild(%d) !\n", __FUNCTION__, __LINE__, ret);
        return -1;
    }

    return 0;
}

int ocr_stream_release_frame(void *frame)
{
    int ret;

    // 失败则返回出错码, 无关远程
    ret = ICStream_Consumer_releaseFrame(g_ocr_stream_handler.p_ic_stream, frame);
    if(ret != IC_OK){
        LOG_ERR("[%s %d]releaseFrame faild(%d) !\n", __FUNCTION__, __LINE__, ret);
        return -1;
    }

    // 发布最新状态至共享, 通信机制出错码
    ret = ICStream_Consumer_commitRemote(g_ocr_stream_handler.p_ic_stream);
    if(ret != IC_OK){
        LOG_ERR("[%s %d]commitRemote faild(%d) !\n", __FUNCTION__, __LINE__, ret);
        return -1;
    }

    return 0;
}

void ocr_stream_init(void)
{
    // 获取ID为cp2ap_scan_stream_id的icstream
    g_ocr_stream_handler.p_ic_stream = IC_Proxy_getRemoteICStream(&g_ocr_stream_handler.ic_stream, cp2ap_scan_stream_id);
    ICStream_Consumer_syncWithProducer(g_ocr_stream_handler.p_ic_stream);
}
