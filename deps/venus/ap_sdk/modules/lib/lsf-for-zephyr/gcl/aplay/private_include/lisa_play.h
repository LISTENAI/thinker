#ifndef __LISA_PLAY_H__
#define __LISA_PLAY_H__

// #include <aplay.h>
typedef enum{
    AMEDIA_COMPR_UNKNOWN = 0, 
    AMEDIA_COMPR_PCM,   
    AMEDIA_COMPR_MP3,
    AMEDIA_COMPR_COUNT,
}amedia_compr_t;

typedef struct{
    amedia_compr_t compr;   /*audio encode type*/
    int rate;               /*sampling bit rate*/
    int channels;           /*channel number*/
    int bits;               /*bits */
    int bitrate;            /*encode bitrate*/
}amedia_fmt_t;

typedef enum{
    APALYER_STATUS_UNKNOWN = 0, /*This status is unknown and exists only if the aplayer is uninitialized or in some other abnormal*/
    APLAYER_STATUS_IDLE ,       /*This status is idle,can start to play*/
    APLAYER_STATUS_RUNING ,     /*This status is runing,can start to stop or pause or drain*/
    APLAYER_STATUS_PAUSE,       /*This status is pause,can release pause convert status to runing*/
    APLAYER_STATUS_DRAINING,    /*This status is drain,cannot operate until drain compelete then status be convert to dile*/
}aplay_status_t;

int lisa_play_create(void);
int lisa_play_destroy(void);
int lisa_play_set_fmt(amedia_fmt_t* fmt);
int lisa_play_start(void);
int lisa_play_pause(void);
int lisa_play_resume(void);
int lisa_play_stop(void);
int lisa_play_drain(void);
aplay_status_t lisa_play_get_status(void);
int lisa_play_write(char* data, uint32_t len);
int lisa_play_write_longbuffur(char* data, uint32_t len);
int lisa_play_flush(void);
int lisa_play_set_pcm_volume(int vol);
bool lisa_play_is_end(void);
#endif /* __LISA_PLAY_H__ */