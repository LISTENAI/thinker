#ifndef _AUDIO_PLAYER_UTILS_VOLUME_H_
#define _AUDIO_PLAYER_UTILS_VOLUME_H_

#include <stdint.h>

typedef struct VolumeContext
{
	int8_t amp_min;
	int8_t amp_max;
	int8_t amp_step;
	int8_t amp_cur;
	int8_t is_mute;
	float multiplier;

	int8_t (*inc_vol)(struct VolumeContext *const ctx);
	int8_t (*dec_vol)(struct VolumeContext *const ctx);
	int8_t (*set_vol)(struct VolumeContext *const ctx, int8_t amp);
	int8_t (*get_vol)(const struct VolumeContext *const ctx);
	int8_t (*mute)(struct VolumeContext *const ctx, int8_t is_mute);
	void (*process)(
		const struct VolumeContext *const ctx, int16_t *const pcm_in, uint16_t sample_cnt);

} VolumeContext;

extern const VolumeContext volume_control_templet;
#endif