#include <zephyr/zephyr.h>
#include "gcl_cb_list.h"
#include "aplay_gcl.h"
#include "task_play.h"
#include "audio_play.h"
#include "comm_service.h"

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(gcl_aplay, CONFIG_LOG_DEFAULT_LEVEL);

static int aplay_gcl_set_state(aplay_gcl_play_state_e to_state);

struct k_mutex aplay_gcl_mutex;

// 定义一个枚举类型的变量aplay_gcl_play_state，并初始化为APLAY_GCL_UNINIT
aplay_gcl_play_state_e aplay_gcl_play_state = APLAY_GCL_UNINIT;
gcl_cb_list_t cb_list = NULL;

void aplay_play_end_callback(void) {
    // done
    int ret = 0;
    gcl_cb_event_dispatch_nodata(cb_list, APLAY_GCL_DONE);
    ret = aplay_gcl_set_state(APLAY_GCL_START);
    if (ret != GCL_OK) {
        LOG_ERR("aplay_play_end_callback failed, state:%d", aplay_gcl_play_state);
        k_mutex_unlock(&aplay_gcl_mutex);
    }
}

/**
 * @brief 初始化模块
 *
 * @return  =0 : 初始化成功
 */
int aplay_gcl_init(void) {
    // 设置状态为APLAY_GCL_IDLE，表示空闲状态
    LOG_DBG("aplay_gcl_init");

    set_play_end_callback(aplay_play_end_callback);
    k_mutex_init(&aplay_gcl_mutex);
    if (aplay_gcl_get_state() != APLAY_GCL_UNINIT) {
        LOG_ERR("aplay_gcl_init failed, state:%d", aplay_gcl_play_state);
        return -1;
    }
    cb_list = gcl_cb_list_create();
    if (cb_list == NULL) {
        LOG_ERR("aplay_gcl_init failed, cb_list is NULL");
        return -1;
    }
    aplay_gcl_set_state(APLAY_GCL_IDLE);
    play_init();
    LOG_DBG("aplay_gcl_init end");
    return 0; 
}

/**
 * @brief 反初始化模块
 *
 * @return  =0 : 反初始化成功
 */
int aplay_gcl_deinit(void){
    // 设置状态为APLAY_GCL_UNINIT，表示反初始化完成
    k_mutex_lock(&aplay_gcl_mutex, K_FOREVER);

    play_uninit();

    int ret = aplay_gcl_set_state(APLAY_GCL_UNINIT);
    if (ret != GCL_OK) {
        LOG_ERR("aplay_gcl_deinit failed, now state:%d", aplay_gcl_get_state());
        k_mutex_unlock(&aplay_gcl_mutex);
        return -GCL_ERR_INVALID_STATE;
    }
    gcl_cb_list_clean_callbacks(cb_list);
    gcl_cb_list_delete(cb_list);
    cb_list = NULL;
    k_mutex_unlock(&aplay_gcl_mutex);
    return 0;
}

/**
 * @brief aplay_gcl模块设置音量大小
 * 
 * @param vol[in] 音量大小：0~10
 * 
 * @return  =0 : 设置成功
 *          <0 : 设置失败
 */
int aplay_gcl_set_pcm_volume(int vol){
    k_mutex_lock(&aplay_gcl_mutex, K_FOREVER);
    static uint16_t last_vol = 0;

    if (vol < 0 || vol > 10) {
        LOG_ERR("aplay_gcl_set_pcm_volume failed, vol:%d", vol);
        k_mutex_unlock(&aplay_gcl_mutex);
        return -GCL_ERR_INVALID_STATE;
    }
    
    if (aplay_gcl_get_state() == APLAY_GCL_UNINIT) {
        LOG_ERR("aplay_gcl_set_pcm_volume failed, state:%d", aplay_gcl_get_state());
        k_mutex_unlock(&aplay_gcl_mutex);
        return -GCL_ERR_INVALID_STATE;
    }

    LOG_INF("aplay_gcl_set_pcm_volume:%d", vol);

	if(last_vol == vol){
        k_mutex_unlock(&aplay_gcl_mutex);
		return GCL_OK;
	}

	ap2cp_play_set_dac_volumn(vol);
    play_set_pcm_volume(1);

    last_vol = vol;
    k_mutex_unlock(&aplay_gcl_mutex);
    return GCL_OK;
}

/**
 * @brief aplay_gcl模块设置pcm格式
 * 
 * @param fmt[in] 格式参数
 * 
 * @return  =0 : 设置成功
 *          <0 : 设置失败
 */
int aplay_gcl_set_fmt(aplay_gcl_fmt_t* fmt){
    k_mutex_lock(&aplay_gcl_mutex, K_FOREVER);
    if (aplay_gcl_get_state() == APLAY_GCL_UNINIT) {
        LOG_ERR("aplay_gcl_set_fmt failed, state:%d", aplay_gcl_get_state());
        k_mutex_unlock(&aplay_gcl_mutex);
        return -GCL_ERR_INVALID_STATE;
    }
    
    int rate, bits, channels;
    if(fmt->rate == 11025)
    {
        rate = samplerate_11025;
    }
    else if(fmt->rate == 16000)
    {
        rate = samplerate_16000;
    }    
    else if(fmt->rate == 22050)
    {
        rate = samplerate_22050;
    }
    else if(fmt->rate == 24000)
    {
        rate = samplerate_24000;
    }
    else if(fmt->rate == 32000)
    {
        rate = samplerate_32000;
    }
    else if(fmt->rate == 44100)
    {
        rate = samplerate_44100;
    }
    else if(fmt->rate == 48000)
    {
        rate = samplerate_48000;
    }
    else
    {
        LOG_ERR("rate %d is not support", fmt->rate);
        k_mutex_unlock(&aplay_gcl_mutex);
        return -GCL_ERR_INVALID_ARG;
    }

    if(fmt->bits == 16)
    {
        /* only supported 16bit pcm now */
        bits = pcm_16bits;
    }
    else
    {
        LOG_ERR("bits %d is not support", fmt->bits);
        k_mutex_unlock(&aplay_gcl_mutex);
        return -GCL_ERR_INVALID_ARG;
    }

    if(fmt->channels == 1)
    {
        channels = pcm_mono;
    }
    else if(fmt->channels == 2)
    {
        channels = pcm_stereo;
    }
    else
    {
        LOG_ERR("channels %d is not support", fmt->channels);
        k_mutex_unlock(&aplay_gcl_mutex);
        return -GCL_ERR_INVALID_ARG;
    }
    LOG_INF("aplay_gcl_set_fmt:rate:%d, bits:%d, channels:%d", rate, bits, channels);
    int ret = play_module_config(rate, channels, bits, 0);
    k_mutex_unlock(&aplay_gcl_mutex);
    
    return ret;
}

/**
 * @brief aplay_gcl模块开始播放音频数据
 * 
 * @param path[in]  pcm数据
 * @param param[in] 播放参数
 * 
 * @return  played_bytes 已播放的字节数
 *          
 */
static int aplay_write(char* data, uint32_t len){
    int ret = send_pcmdata_to_play(data, len, 0);
    return ret;
}

int aplay_gcl_write(char* data, uint32_t len)
{
    // printk("lisa_play_write_longbuffur data:%p len:%d\r\n", data, len);
    k_mutex_lock(&aplay_gcl_mutex, K_FOREVER);
    int ret = aplay_gcl_set_state(APLAY_GCL_RUNNING);
    if (ret != GCL_OK) {
        LOG_ERR("aplay_gcl_write failed, state:%d", aplay_gcl_play_state);
        k_mutex_unlock(&aplay_gcl_mutex);
        return -GCL_ERR_INVALID_STATE;
    }
    int bytesperframe = 1024;
    int played_bytes = 0;
    int write = 0;
	while (played_bytes < len)
	{
		// wait_for_play_running();
		// memcpy(temp_buf, (char *)audio_addr + played_bytes, bytesperframe);
		// write = send_pcmdata_to_play(temp_buf, bytesperframe, 0);
        if(len - played_bytes < bytesperframe){
            write = aplay_write(&data[played_bytes], len - played_bytes);
        }else{
            write = aplay_write(&data[played_bytes], bytesperframe);
        }
		played_bytes += write;
		// printk("lisa_play_write: %d bytes played: %d\r\n", write, played_bytes);
		if(write != bytesperframe)
		{
			k_msleep(10);
		}
	} 
    k_mutex_unlock(&aplay_gcl_mutex);
    return played_bytes;
}

/**
 * @brief aplay_gcl模块开始播放
 * 
 * @return  =0 : 成功
 *          <0 : 失败
 */
int aplay_gcl_start(void){
    // 设置状态为APLAY_GCL_IDLE，表示空闲状态
    k_mutex_lock(&aplay_gcl_mutex, K_FOREVER);

    aplay_gcl_set_state(APLAY_GCL_START);
    int ret = play_module_start(0);
    // ret = play_module_suspend(0);
    k_mutex_unlock(&aplay_gcl_mutex);
    return ret;
}

/**
 * @brief aplay_gcl模块暂停播放音频文件
 * 
 * @return  =0 : 暂停成功
 *          <0 : 暂停失败
 */
int aplay_gcl_pause(void){
    // 设置状态为APLAY_GCL_IDLE，表示空闲状态
    k_mutex_lock(&aplay_gcl_mutex, K_FOREVER);
    aplay_gcl_set_state(APLAY_GCL_PAUSE);
    int ret = play_module_suspend(0);
    k_mutex_unlock(&aplay_gcl_mutex);
    // ret = play_module_suspend(0);
    return ret;
}

/**
 * @brief aplay_gcl模块恢复播放音频文件
 * 
 * @return  =0 : 恢复成功
 *          <0 : 恢复失败
 */
int aplay_gcl_resume(void){
    k_mutex_lock(&aplay_gcl_mutex, K_FOREVER);
    // 设置状态为APLAY_GCL_RUNNING，表示正在播放
    int ret = play_module_resume(0);
    if (ret == 0) {
        aplay_gcl_set_state(APLAY_GCL_RUNNING);
    }
    // ret = play_module_resume(0);
    k_mutex_unlock(&aplay_gcl_mutex);
    return ret;
}

/**
 * @brief aplay_gcl模块停止播放音频文件
 * 
 * @return  =0 : 停止成功
 *          <0 : 停止失败
 */
int aplay_gcl_stop(void){
    int ret = 0;
    k_mutex_lock(&aplay_gcl_mutex, K_FOREVER);

    ret = play_module_stop(0);
    if (ret != 0)
    {
        LOG_ERR("aplay_gcl_stop failed, state:%d", aplay_gcl_play_state);
        k_mutex_unlock(&aplay_gcl_mutex);
        return -GCL_ERR_INVALID_STATE;
    }

    ret = aplay_gcl_set_state(APLAY_GCL_IDLE);
    if (ret != 0)
    {
        LOG_ERR("aplay_gcl_stop failed, state:%d", aplay_gcl_play_state);
        k_mutex_unlock(&aplay_gcl_mutex);
        return -GCL_ERR_INVALID_STATE;
    }

    gcl_cb_event_dispatch_nodata(cb_list, APLAY_GCL_STOPED);
    
    k_mutex_unlock(&aplay_gcl_mutex);
    return ret;
}

/**
 * @brief aplay_gcl模块播放完成停止播放音频
 * 
 * @return  =0 : 停止成功
 *          <0 : 停止失败
 */
int aplay_gcl_play_done_stop(void){
    int ret = 0;
    k_mutex_lock(&aplay_gcl_mutex, K_FOREVER);
    while(aplay_gcl_get_state() != APLAY_GCL_START){
        k_msleep(1);
    }

    ret = aplay_gcl_set_state(APLAY_GCL_IDLE);
    if (ret != 0)
    {
        LOG_ERR("aplay_gcl_play_done_stop failed, state:%d", aplay_gcl_play_state);
        k_mutex_unlock(&aplay_gcl_mutex);
        return -GCL_ERR_INVALID_STATE;
    }
    ret = play_module_stop(0);
    k_mutex_unlock(&aplay_gcl_mutex);
    return ret;
}

/**
 * @brief aplay_gcl模块获取当前播放状态
 * 
 * @return  播放状态枚举类型
 */
aplay_gcl_play_state_e aplay_gcl_get_state(void){
    // 返回当前播放状态
    return aplay_gcl_play_state;
}

/**
 * @brief aplay_gcl模块设置回调函数
 * 
 * @param state[in] 状态
 * @param func[in] 回调函数指针
 * 
 * @return  =0 : 设置成功
 */
int aplay_gcl_add_callback(aplay_gcl_play_state_e state, aplay_gcl_event_cb_t aplay_event_cb, void *arg){
    if(aplay_event_cb == NULL || cb_list == NULL){
        return -GCL_ERR_INVALID_ARG;
    }

    int ret = GCL_OK;
    ret = gcl_cb_list_add_callback(cb_list, state, (gcl_event_cb_t)aplay_event_cb, arg);

    return ret;
}

int aplay_gcl_remove_callback(aplay_gcl_event_cb_t aplay_event_cb){
    if(cb_list == NULL){
        return -GCL_ERR_INVALID_ARG;
    }

    int ret = 0;
    ret = gcl_cb_list_remove_callback(cb_list, (gcl_event_cb_t)aplay_event_cb);

    return ret;
}

/**
 * @brief aplay_gcl模块设置当前模块状态
 * 
 * @return  =0 : 设置成功
 */
static int aplay_gcl_set_state(aplay_gcl_play_state_e to_state){
    // 如果输入的状态与当前状态相同，则无需进行操作
    LOG_DBG("aplay_gcl_set_state to %d", to_state);
    if (aplay_gcl_get_state() == to_state) {
        LOG_DBG("aplay_gcl_set_state same state %d", to_state);
        gcl_cb_event_dispatch_nodata(cb_list, to_state);
        return GCL_OK;
    }
    // 判断传入的状态是否为合法值
    if (to_state < APLAY_GCL_UNINIT || to_state > APLAY_GCL_DONE) {
        LOG_ERR("aplay_gcl_set_state invalid state %d", to_state);
        goto err;
    }

    // 根据当前状态和目标状态做出不同的处理
    switch(aplay_gcl_get_state()) {
        case APLAY_GCL_UNINIT:
            if (to_state == APLAY_GCL_IDLE) {
                aplay_gcl_play_state = to_state;
                gcl_cb_event_dispatch_nodata(cb_list, to_state);
            } else {
                goto err;
            }
            if (to_state == APLAY_GCL_UNINIT)
            {
                goto err;
            }
            
            break;
        case APLAY_GCL_IDLE:
            if (to_state == APLAY_GCL_START || to_state == APLAY_GCL_RUNNING || to_state == APLAY_GCL_UNINIT) {
                aplay_gcl_play_state = to_state;
                gcl_cb_event_dispatch_nodata(cb_list, to_state);
            } else {
                goto err;
            }
            break;
        case APLAY_GCL_START:
            if (to_state == APLAY_GCL_RUNNING || to_state == APLAY_GCL_PAUSE || to_state == APLAY_GCL_IDLE) {
                aplay_gcl_play_state = to_state;
                gcl_cb_event_dispatch_nodata(cb_list, to_state);
            } else {
                goto err;
            }
            break;
        case APLAY_GCL_RUNNING:
            if (to_state == APLAY_GCL_PAUSE || to_state == APLAY_GCL_DONE || to_state == APLAY_GCL_START || to_state == APLAY_GCL_IDLE) {
                aplay_gcl_play_state = to_state;
                if (to_state != APLAY_GCL_START)
                {
                    gcl_cb_event_dispatch_nodata(cb_list, to_state);
                }
            } else {
                goto err;
            }
            break;
        case APLAY_GCL_PAUSE:
            if (to_state == APLAY_GCL_RUNNING || to_state == APLAY_GCL_IDLE) {
                aplay_gcl_play_state = to_state;
                gcl_cb_event_dispatch_nodata(cb_list, to_state);
            } else {
                goto err;
            }
            break;
        default:
            LOG_ERR("aplay_gcl_set_state unsupport %d", to_state);
            goto err;
    }

    return 0;
err:
    LOG_ERR("aplay_gcl_set_state %d to %d failed", aplay_gcl_get_state(), to_state);
    return -GCL_ERR_INVALID_STATE;
}

