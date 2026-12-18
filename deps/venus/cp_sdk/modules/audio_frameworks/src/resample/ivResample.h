/*
	使用说明:
	1.定义/分配一个RESAMPLE结构变量,用ReSample_Init进行初始化(必须)
	2.给定输入的采样点数用GetMaxOutSamples获得最大可能输出的采样点数,便于分配输出数据空间(可选)
	3.用ReSample函数进行采样率转换(必须)
*/
#ifndef __ReSample_H__
#define __ReSample_H__

#include "ivErrorCode.h"
#include "ivRSConfig.h"
#include "ivFilterCoef.h"

#if defined(__cplusplus)
extern "C" {
#endif

/*
 *	转采样使用标志
 */
typedef enum _RESAMPLE_FLAG{
	RS_DEFAULT = 0,
	RS_EXACT_RATE = 1L << 1,
	RS_STILL_IMAGE = 1L << 2,
	RS_MASK = ( (RS_EXACT_RATE | RS_STILL_IMAGE) ),
	RS_UNUSED_FLAG = ~RS_MASK
}RESAMPLE_FLAG;

typedef struct _tagReSampleData RESAMPLE, *PRESAMPLE;

struct _tagReSampleData
{
	/* 滤波器操作标志 */
	ivInt32 m_nFlag;

	/* 抽取和插值的相关倍数 */
	ivInt m_L;
	ivInt m_M;
	ivInt m_OldL;
	ivInt m_OldM;

	/* 每个滤波器长度 */
	ivInt m_K;

	/* 滤波器阶数 */
	ivInt m_N;

	/* 输入输出采样率 */
	ivInt m_nInputRate;
	ivInt m_nOutputRate;

	/* 增益 */
	ivInt16	m_fGain;

	/* 滤波器截至频率 */
	ivInt		m_nFc;

	/* 多相滤波器 */
	ivInt16 	m_pCoeff[FILTER_MAX_BUFFSIZE];

	/* 长度为K的2倍长度+(M)+最糟情况的剩余样本(M-1) */
	ivInt16	m_pPrePCM[ 2*(FILTER_MAX_K+FILTER_MAX_M)-1 ];
	ivInt		m_piStep[FILTER_MAX_L * 4];
	ivInt		m_iRes;
	ivInt		m_nPrevBuf;

	/* 输入输出Sample累加 */
	ivUInt32 m_ix;
	ivUInt32 m_iy;
};

/* 初始化　*/
ivStatus ivCall ReSample_Init(PRESAMPLE hReSample,			/* 采样转换句柄 */
					   ivUInt16 PcmInRate,		/* 入声音数据采样率 */
					   ivUInt16 PcmOutRate,		/* 输出声音数据采样率 */
					   ivInt32 nFlag);			/* RESAMPLE_FLAG标志，默认为RS_DEFAULT即可 */

/* 给定输入的采样点数 返回最大可能输出采样点数 */
ivStatus ivCall GetMaxOutSamples(PRESAMPLE hReSample, ivUInt32 nuSamples);

/* 进行采样转换 返回采样转换后采样点数 */
ivStatus ivCall ReSample(PRESAMPLE hReSample,					/* 采样转换句柄 */
					ivPInt16 PcmIn,						/* 原始声音数据 */
					ivPInt16 PcmOut,					/* 采样转换后声音数据 */
					ivPInt32 nInputSize,
					ivPInt32 nOutputSize);				/* 本次需要转换的采样点数 */
					   

#if defined(__cplusplus)
}
#endif

#endif /* __ReSample_H__ */
