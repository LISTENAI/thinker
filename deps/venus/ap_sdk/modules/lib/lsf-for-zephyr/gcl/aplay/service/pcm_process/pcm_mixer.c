#include "pcm_mixer.h"

#define ABS(a) ((a) > 0 ? (a) : -(a))
#define DYNAMIC_SCALE (1)

int8_t pcm_mixer_2ch(const int16_t *const ch1, const int16_t *const ch2, int16_t *const ch_mixed,
					 const uint32_t sample_count)
{
	int32_t sample;
	uint32_t i;
	float scale_1;

#if DYNAMIC_SCALE
	uint64_t sum_1 = 0;
	uint64_t sum_2 = 0;
	for (i = 0; i < sample_count; i++)
	{
		sum_1 += ABS(ch1[i]);
		sum_2 += ABS(ch2[i]);
	}
	scale_1 = 1.0f * sum_1 / (sum_1 + sum_2);
#else
	scale_1 = 0.5;
#endif

	for (i = 0; i < sample_count; i++)
	{
		sample = (ch1[i] - ch2[i]) * scale_1 + ch2[i];
		if (sample > INT16_MAX)
		{
			sample = INT16_MAX;
		}
		else if (sample < INT16_MIN)
		{
			sample = INT16_MIN;
		}
		ch_mixed[i] = sample;
	}
	return 0;
}

int8_t pcm_mixer_stereo(
	const int16_t *const ch, int16_t *const ch_mixed, const uint32_t sample_count)
{
	int32_t sample;
	uint32_t i, j;

	for (i = 0, j = 0; i < sample_count; i += 2)
	{
		sample = ((ch[i] - ch[i + 1]) >> 1) + ch[i + 1];
		if (sample > INT16_MAX)
		{
			sample = INT16_MAX;
		}
		else if (sample < INT16_MIN)
		{
			sample = INT16_MIN;
		}
		ch_mixed[j++] = sample;
	}
	return 0;
}

int8_t pcm_mixer_mono_to_stereo(
	const int16_t *const mono, int16_t *const stereo, const uint32_t sample_count)
{
	int16_t sample;
	uint32_t i, j;
	for (i = 0, j = 0; i < sample_count; i++)
	{
		sample = mono[i];
		stereo[j++] = sample;
		stereo[j++] = sample;
	}
	return 0;
}
