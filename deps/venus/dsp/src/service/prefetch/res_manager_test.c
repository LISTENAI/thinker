#include "res_manager.h"
#include "crc32.h"
#include <xtensa/xos.h>
#include "venus_log.h"

#define OCR_RES_CRC         (0xd31af84e)
#define XTTS_RES_CRC        (0x349efed2)
#define TRANS_RES_CRC       (0xe324a7a9)

#ifndef ALIGN
#define ALIGN(n) __attribute__((aligned(n)))
#endif

ALIGN(32) uint8_t g_res_fetchbuf[FETCH_BUF_SIZE];

// static XosThread res_manager_tcb;
// static ALIGN(4) uint8_t res_manager_stk[XCHAL_TOTAL_SA_SIZE + 0x600];

extern int32_t res_manager_task(void * arg, int32_t unused);

void hexdump(char *buf, int len)
{
    int i = 0;

    tfp_printf("\r\n----------------------hexdump 0x%x------------------------\r\n", (uint32_t)buf);
    for(i = 0; i < len; i++) {
        tfp_printf("%02x ", buf[i]);
        if( (i+1) % 16 == 0) {
            tfp_printf("\r\n");
        }
    }

    if(i%16 != 0) {
        tfp_printf("\r\n");
    }

    tfp_printf("---------------------hexdump-------------------------\r\n");
}

int fetch_ocr(void)
{
    int ret = 0;
    res_fetch_info_t _info;

    CLOGI("****** fetch_ocr start *******");    

    ret = res_manager_prefetch(OCR_TOTAL);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    // xos_thread_sleep_msec(1000);

    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(OCR_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, OCR_RES_LEN, 0);
        if(crc == OCR_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
        // hexdump((void *)_info.ram_addr, 512);
    }

    ret = res_manager_release(OCR_TOTAL);
    if(ret){
        CLOGE("res_manager_release faild(%d)", ret);
    }   

    return ret; 
}

int fetch_xtts(void)
{
    int ret = 0;
    res_fetch_info_t _info;

    CLOGI("****** fetch_xtts start *******");   
    ret =res_manager_prefetch(XTTS_TOTAL);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    // xos_thread_sleep_msec(1000);   

    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(XTTS_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, XTTS_RES_LEN, 0);
        if(crc == XTTS_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
    }

    ret =res_manager_release(XTTS_TOTAL);
    if(ret){
        CLOGE("res_manager_release faild(%d)", ret);
    } 

    return ret; 
}

int fetch_trans(void)
{
    int ret = 0;
    res_fetch_info_t _info;

    CLOGI("****** fetch_trans start *******");   
    ret = res_manager_prefetch(TRANS_TOTAL);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    // xos_thread_sleep_msec(1000);

    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(TRANS_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, TRANS_RES_LEN, 0);
        if(crc == TRANS_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
    }

    ret = res_manager_release(TRANS_TOTAL);
    if(ret){
        CLOGE("res_manager_release faild(%d)", ret);
    }

    return ret; 
}

int fetch_flow(void)
{
    int ret = 0;
    res_fetch_info_t _info;

    CLOGI("****** fetch_flow start *******");    

    ret = fetch_ocr();

    ret = fetch_ocr();

    ret = fetch_xtts();

    ret = fetch_trans();

    return ret;
}

int xtts_postposition_flow(void)
{
    int ret = 0;
    res_fetch_info_t _info;

    CLOGI("****** xtts_postposition_flow start *******");    
    ret = res_manager_prefetch(OCR_TOTAL);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }


    ret = res_manager_prefetch(TRANS_PARTA);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(OCR_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, OCR_RES_LEN, 0);
        if(crc == OCR_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
    }


    ret = res_manager_release(OCR_TOTAL);
    if(ret){
        CLOGE("res_manager_release faild(%d)", ret);
    }   

    ret = res_manager_prefetch(TRANS_PARTB);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }


    ret = res_manager_prefetch(XTTS_PARTA);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(TRANS_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, TRANS_RES_LEN, 0);
        if(crc == TRANS_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
        // hexdump((void *)_info.ram_addr, 512);
    }

    ret =res_manager_release(TRANS_TOTAL);
    if(ret){
        CLOGE("res_manager_release faild(%d)", ret);
    }

    ret = res_manager_prefetch(XTTS_PARTB);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(XTTS_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, XTTS_RES_LEN, 0);
        if(crc == XTTS_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
    }

    ret =res_manager_release(XTTS_TOTAL);
    if(ret){
        CLOGE("res_manager_release faild(%d)", ret);
    }

    return ret;
}

int xtts_preposition_flow(void)
{
    int ret = 0;
    res_fetch_info_t _info;

    CLOGI("****** xtts_preposition_flow start *******");

    ret = res_manager_prefetch(OCR_TOTAL);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    // xos_thread_sleep_msec(1000);

    ret = res_manager_prefetch(XTTS_PARTA);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    // xos_thread_sleep_msec(1000);

    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(OCR_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, OCR_RES_LEN, 0);
        if(crc == OCR_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
    }

    ret = res_manager_release(OCR_TOTAL);
    if(ret){
        CLOGE("res_manager_release faild(%d)", ret);
    }

    // xos_thread_sleep_msec(1000);

    ret = res_manager_prefetch(XTTS_PARTB);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    // xos_thread_sleep_msec(1000);

    ret =res_manager_prefetch(TRANS_PARTA);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    // xos_thread_sleep_msec(1000);

    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(XTTS_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, XTTS_RES_LEN, 0);
        if(crc == XTTS_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
    }

    ret =res_manager_release(XTTS_TOTAL);
    if(ret){
        CLOGE("res_manager_release faild(%d)", ret);
    }

    // xos_thread_sleep_msec(1000);

    ret =res_manager_prefetch(TRANS_PARTB);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    // xos_thread_sleep_msec(1000);

    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(TRANS_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, TRANS_RES_LEN, 0);
        if(crc == TRANS_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
        // hexdump((void *)_info.ram_addr, 512);
    }

    ret =res_manager_release(TRANS_TOTAL);
    if(ret){
        CLOGE("res_manager_release faild(%d)", ret);
    }

    CLOGI("****** xtts_preposition_flow end *******");

    return ret;
}

int double_fetch_flow(void)
{
    int ret = 0;
    res_fetch_info_t _info;

    CLOGI("****** double_fetch start *******");    

    ret = res_manager_prefetch(XTTS_PARTA);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    ret = res_manager_prefetch(XTTS_PARTB);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(XTTS_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, XTTS_RES_LEN, 0);
        if(crc == XTTS_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
    }else{
        CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d)", _info.type, _info.ram_addr, _info.size);
    }

    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(XTTS_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, XTTS_RES_LEN, 0);
        if(crc == XTTS_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
    }else{
        CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d)", _info.type, _info.ram_addr, _info.size);
    }

    ret =res_manager_release(XTTS_TOTAL);
    if(ret){
        CLOGE("res_manager_release faild(%d)", ret);
    } 

    return ret;
}

int stop_prefetching_flow(void)
{
    int ret = 0;
    res_fetch_info_t _info;

    CLOGI("****** stop_prefetching_flow start *******");

    //1 预加载ocr资源
    ret = res_manager_prefetch(OCR_TOTAL);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    //2 在预加载ocr资源过程中，fetch xtts资源，此时正常逻辑应该是不会产生OCR资源加载完毕的回调，同时xtss资源加载正常
    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(XTTS_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, XTTS_RES_LEN, 0);
        if(crc == XTTS_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
    }

    //3 释放xtts资源
    ret = res_manager_release(XTTS_TOTAL);
    if(ret){
        CLOGE("res_manager_release faild(%d)", ret);
    } 

    return ret;
}

int load_flow(void)
{
    int ret = 0;
    res_fetch_info_t _info;

    CLOGI("****** load_flow start *******");

    //1 预加载ocr资源
    ret = res_manager_prefetch(OCR_TOTAL);
    if(ret){
        CLOGE("res_manager_prefetch faild(%d)", ret);
    }

    //2 等待该资源加载完毕
    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(OCR_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, OCR_RES_LEN, 0);
        if(crc == OCR_RES_CRC){
            CLOGI("fetch ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }

    }

    //3 不释放上次资源，直接强制加载xtts资源
    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(XTTS_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, XTTS_RES_LEN, 0);
        if(crc == XTTS_RES_CRC){
            CLOGI("fetch frist ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch frist faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
    }

    //4 不释放资源，再次强制加载xtts资源
    memset(&_info, 0, sizeof(res_fetch_info_t));
    ret = res_manager_fetch(XTTS_TOTAL, &_info);
    if(0 == ret){
        uint32_t crc = crc32_calc((void *)_info.ram_addr, XTTS_RES_LEN, 0);
        if(crc == XTTS_RES_CRC){
            CLOGI("fetch twice ok !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
        }else{
            CLOGE("fetch twice faild !!!(res:0x%x addr:0x%x size:%d crc:0x%x)", _info.type, _info.ram_addr, _info.size, crc);
            ret = -1;
        }
    }


    //5 释放xtts资源
    ret =res_manager_release(XTTS_TOTAL);
    if(ret){
        CLOGE("res_manager_release faild(%d)", ret);
    } 

_end:
    return ret;
}

void res_manager_test(void)
{
    int ret = 0;

    //用于测试加载数据
    crc32_init(0);

    res_manager_config_t cfg;
    cfg.buf_base = (uint32_t)g_res_fetchbuf;
    cfg.buf_len = sizeof(g_res_fetchbuf);
    res_manager_init(&cfg);

    //等待res_manager_task运行
    xos_thread_sleep_msec(1000);

    ret = stop_prefetching_flow();
    if(ret != 0){
        CLOGE("stop_prefetching_flow faild");
        goto _end;
    }

    ret = load_flow();
    if(ret != 0){
        CLOGE("load_flow faild");
        goto _end;
    }

    ret = xtts_preposition_flow();
    if(ret != 0){
        CLOGE("xtts_preposition_flow faild");
        goto _end;
    }

    ret = fetch_flow();
    if(ret != 0){
        CLOGE("fetch_flow faild");
        goto _end;
    }

    ret = xtts_preposition_flow();
    if(ret != 0){
        CLOGE("xtts_preposition_flow faild");
        goto _end;
    }

    ret = double_fetch_flow();
    if(ret != 0){
        CLOGE("double_fetch_flow faild");
        goto _end;
    }

    res_manager_mode_set(XTTS_POSTPOSITION_MODE);

    ret = fetch_flow();
    if(ret != 0){
        CLOGE("fetch_flow faild");
        goto _end;
    }

    ret = xtts_postposition_flow();
    if(ret != 0){
        CLOGE("xtts_postposition_flow faild");
        goto _end;
    }

    ret = xtts_postposition_flow();
    if(ret != 0){
        CLOGE("xtts_postposition_flow faild");
        goto _end;
    }    
_end:
    while(1){
        xos_thread_sleep_msec(1000);
    }
}
