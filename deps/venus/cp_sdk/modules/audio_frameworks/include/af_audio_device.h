/*
 * Project:      Audio Device Interface
 */

#ifndef __AF_AUDIO_DEVICE_H
#define __AF_AUDIO_DEVICE_H

#include <stdint.h>
#include <stdbool.h>

#include "audio_frameworks.h"

// typedef void (*AF_AUDIO_DEVICE_SignalEvent_t) (uint32_t event);

typedef enum _AF_AUDIOFORMAT_SAMPLERATE_tag{
    AF_AUDIOFORMAT_SAMPLERATE_16K,
    AF_AUDIOFORMAT_SAMPLERATE_48K
} AF_AUDIOFORMAT_SAMPLERATE;

typedef enum _AF_AUDIODEVICE_PARAM_KEY_tag {
  AF_AUDIODEVICE_PARAM_GAIN_A_LEFT,
  AF_AUDIODEVICE_PARAM_GAIN_A_RIGHT,
  AF_AUDIODEVICE_PARAM_GAIN_D_LEFT,
  AF_AUDIODEVICE_PARAM_GAIN_D_RIGHT,
} AF_AUDIODEVICE_PARAM_KEY;

typedef struct _AF_AudioDevice_Param_tag {
  AF_AUDIODEVICE_PARAM_KEY  key;
  int32_t                   value;
} AF_AudioDevice_Param;

struct _AF_AudioInDevice_tag {

  int32_t                   (*Init)(void);

  // int32_t                (*Uninit)(void);

  int32_t                   (*Enable)(void);

  int32_t                   (*StartStream)(void);

  int32_t                   (*GetAudioFormat)(AF_AudioFormat *out);

  int32_t                   (*GetSampleRate)(void);

  int32_t                   (*SetParameter)(const AF_AudioDevice_Param *params, uint32_t paramCount);

  int32_t                   (*GetParameter)(AF_AudioDevice_Param *params, uint32_t paramCount);

};


struct _AF_AudioOutDevice_tag {

  int32_t                   (*Init)(void);

  // int32_t                (*Uninit)(void);

  int32_t                   (*Enable)(void);

  int32_t                   (*Async_StreamFromBuf)(const void *data, uint32_t len, bool pending);

  int32_t                   (*GetAudioFormat)(AF_AudioFormat *out);

  int32_t                   (*GetSampleRate)(void);

  int32_t                   (*Mute)(void);

  int32_t                   (*Unmute)(void);

  int32_t                   (*SetVolume)(float left, float right);

  int32_t                   (*SetParameter)(const AF_AudioDevice_Param *params, uint32_t paramCount);

  int32_t                   (*GetParameter)(AF_AudioDevice_Param *params, uint32_t paramCount);

};

#endif /* __AF_AUDIO_DEVICE_H */
