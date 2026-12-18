#ifndef _AUDIO_PLAYER_UTILS_PCM_MIXER_H_
#define _AUDIO_PLAYER_UTILS_PCM_MIXER_H_

#include <stdint.h>

#ifndef INT16_MAX
#define INT16_MAX (32767)
#endif
#ifndef INT16_MIN
#define INT16_MIN (-32768)
#endif

int8_t pcm_mixer_2ch(const int16_t *const ch1, const int16_t *const ch2, int16_t *const ch_mixed,
					 const uint32_t sample_count);
/*
 *const int16_t *const ch, 原始双声道音频数据
 *int16_t *const ch_mixed，混音后的单声道音频数据
 *sample_count,双声道音频的采样点数 = 单声道采样点数*2,  16位采样深度即是short型音频数据个数
 */
int8_t pcm_mixer_stereo(
	const int16_t *const ch, int16_t *const ch_mixed, const uint32_t sample_count);
int8_t pcm_mixer_mono_to_stereo(
	const int16_t *const mono, int16_t *const stereo, const uint32_t sample_count);

#endif
