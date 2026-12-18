#include "volume.h"
#include "amplifier.h"
#include <string.h>

static int8_t normalize_amp(const struct VolumeContext *const ctx, int8_t amp)
{
	if (amp >= ctx->amp_min && amp <= ctx->amp_max)
	{
		return amp;
	}
	else if (amp < ctx->amp_min)
	{
		return ctx->amp_min;
	}
	else /* if (amp > ctx->amp_max) */
	{
		return ctx->amp_max;
	}
}

static int8_t set_vol(struct VolumeContext *const ctx, int8_t amp)
{
	//Fixme: let the software volumn become a fix value
	amp = normalize_amp(ctx, amp);
	ctx->amp_cur = amp;
	ctx->multiplier = 1;
	// ctx->multiplier = calc_multiplier(amp);
	return amp;
}

static int8_t inc_vol(struct VolumeContext *const ctx)
{
	int8_t amp = ctx->amp_cur + ctx->amp_step;
	return set_vol(ctx, amp);
}

static int8_t dec_vol(struct VolumeContext *const ctx)
{
	int8_t amp = ctx->amp_cur - ctx->amp_step;
	return set_vol(ctx, amp);
}

static int8_t get_vol(const struct VolumeContext *const ctx)
{
	return ctx->amp_cur + 100;
}

static int8_t mute(struct VolumeContext *const ctx, int8_t is_mute)
{
	ctx->is_mute = is_mute;
	return 0;
}

static void process_16bits(
	const struct VolumeContext *const ctx, int16_t *const pcm_in, uint16_t sample_cnt)
{
	if (!ctx->is_mute)
	{
		amplifier_16bits(pcm_in, sample_cnt, pcm_in, ctx->multiplier);
	}
	else
	{
		memset(pcm_in, 0, sample_cnt << 1);
	}
}

/* should not use this constant directly, just copy */
const VolumeContext volume_control_templet = {
	.amp_min = -80,
	.amp_max = 20,
	.amp_step = 2,
	.amp_cur = -20,
	.is_mute = 0,
	.multiplier = 1, /* according to amp_cur */
	.inc_vol = inc_vol,
	.dec_vol = dec_vol,
	.set_vol = set_vol,
	.get_vol = get_vol,
	.mute = mute,
	.process = process_16bits,
};
