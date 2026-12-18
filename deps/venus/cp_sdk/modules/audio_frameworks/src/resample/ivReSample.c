
// #include "ivPCH.h"
#include "ivResample.h"
#include "ivFilterCoef.h"

#define ivMax(a,b)  (((a)>(b))?(a):(b))
#define ivMin(a,b)  (((a)<(b))?(a):(b))
#define EsSaturate(v,l,u)	ivMin(ivMax(v,l),u)
#define SATURATE16(x) (ivInt16)EsSaturate(x,IV_MIN_INT16,IV_MAX_INT16)

ivStatus ivCall ReSample_Init(PRESAMPLE hReSample, ivUInt16 PcmInRate, ivUInt16 PcmOutRate, ivInt32 nFlag)
{
	ivInt	i, j;
	ivInt	n;
	ivInt	nFilter = 0;
	ivPInt16	filterCoef = ivNull; /* 滤波器系数（预存的滤波器，或者是新产生的滤波器） */
	ivPInt16	pCoeff;
	ivInt16		pNewCoeff[FILTER_MAX_BUFFSIZE] = {0};

	/* 初始化变量 */
	hReSample->m_nFlag = 0;
	hReSample->m_L = 0;
	hReSample->m_M = 0;
	hReSample->m_OldL = 0;
	hReSample->m_OldM = 0;
	hReSample->m_K = 0;
	hReSample->m_N = 0;
	hReSample->m_nInputRate = 0;
	hReSample->m_nOutputRate = 0;
	hReSample->m_fGain = 1;
	hReSample->m_nFc = 1;
	hReSample->m_iRes = 0;
	hReSample->m_ix = 0;
	hReSample->m_iy = 0;

	if( (nFlag & RS_MASK) & RS_EXACT_RATE )
	{
		hReSample->m_nInputRate  = PcmInRate;
		hReSample->m_nOutputRate = PcmOutRate;
	}
	else
	{
		hReSample->m_nInputRate  = (PcmInRate + 500) / 1000;
		hReSample->m_nOutputRate = (PcmOutRate + 500) / 1000;
	}

	/* 求转采样时的L和M */
	{
		ivInt a, b, r;
		a = hReSample->m_nInputRate;
		b = hReSample->m_nOutputRate;
		while( b != 0 )
		{
			r = a % b;
			a = b;
			b = r;
		}
		/* a 为最大公约数 */
		hReSample->m_L = hReSample->m_nOutputRate / a;
		hReSample->m_M = hReSample->m_nInputRate  / a;
	}

	/* 输入和输出采样率相同 */
	if ( hReSample->m_L == hReSample->m_M )
	{
		return ivErr_OK;
	}
	if ( hReSample->m_L == hReSample->m_OldL && hReSample->m_M == hReSample->m_OldM && hReSample->m_nFlag == nFlag )
	{
		return ivErr_OK;
	}

	hReSample->m_OldL = hReSample->m_L;
	hReSample->m_OldM = hReSample->m_M;
	hReSample->m_nFlag= nFlag;

	/* 计算增益 */
	hReSample->m_fGain = hReSample->m_L;

	/* 根据L和M选取滤波器 */
	hReSample->m_nFc = hReSample->m_L < hReSample->m_M ? hReSample->m_M : hReSample->m_L;
	if ( (nFlag & RS_MASK) & RS_STILL_IMAGE )
	{
		/* 这样选的目的是在2倍以内的转采样中，高频有镜像，频谱不是空的 */
		if ( hReSample->m_L < (hReSample->m_M<<1) )
			hReSample->m_nFc = hReSample->m_M;
	}

	/* 选择滤波器 */
	if( (nFlag & RS_MASK) & RS_EXACT_RATE )
	{
		/* 精确选取滤波器 */
		for ( nFilter = 0; nFilter < G_FILTER_NUM; nFilter ++ )
		{
			if ( G_Fc[nFilter] == hReSample->m_nFc )
				break;
		}
	}
	else
	{
		/* 选取一个近似的滤波器 */
		for ( nFilter = 0; nFilter < G_FILTER_NUM-1; nFilter ++ )
		{
			if ( G_Fc[nFilter] <= hReSample->m_nFc && hReSample->m_nFc < G_Fc[nFilter+1] )
				break;
		}
	}
	{
		hReSample->m_N = G_N[nFilter];
		filterCoef = (ivPInt16)G_FILTERCOEF[nFilter];
	}

	/* 生成多相滤波器结构 */
	hReSample->m_K = (hReSample->m_N + hReSample->m_L - 1) / hReSample->m_L; /* K取上整 */

	/* 初始化多相滤波器空间和中间缓冲区 */
	memset(hReSample->m_pCoeff, 0, sizeof(ivInt16) * FILTER_MAX_BUFFSIZE);
	memset(hReSample->m_piStep, 0, sizeof(ivInt) * FILTER_MAX_L * 4);

	pCoeff = hReSample->m_pCoeff;
	for( i = 0, n = 0; i < hReSample->m_L; ++ i )
	{
		for( j = n; j < hReSample->m_K * hReSample->m_L; j += hReSample->m_L )
		{
			if ( j<hReSample->m_N )
			{
				*pCoeff++ = filterCoef[j];
			}
			else
			{
				*pCoeff++ = 0;
			}
		}

		n += hReSample->m_M;
		hReSample->m_piStep[i] = 0;
		while(n >= hReSample->m_L)
		{
			hReSample->m_piStep[i] ++;
			n -= hReSample->m_L;
		}
	}

	/* 长度为K的2倍长度+(M)+最糟情况的剩余样本(M-1) */
	hReSample->m_nPrevBuf = ((hReSample->m_K+hReSample->m_M-1)/hReSample->m_M+1)*hReSample->m_M + hReSample->m_K;
	ivAssert(hReSample->m_nPrevBuf < 2*(FILTER_MAX_K+FILTER_MAX_M)-1);
	memset(hReSample->m_pPrePCM, 0, sizeof(ivInt16) * (2*(FILTER_MAX_K+FILTER_MAX_M)-1));
	return ivErr_OK;
}

ivStatus ivCall GetMaxOutSamples(PRESAMPLE hReSample, ivUInt32 nInputSample)
{
	ivUInt32 nOutputSample = nInputSample;

	ivAssert(hReSample != ivNull);

	/* 返回输出多少个sample点 */
	ivAssert(hReSample->m_M != 0);
	if( hReSample->m_M != 0 )
	{
		nOutputSample = (ivUInt32)((nInputSample * hReSample->m_L + hReSample->m_M - 1) / hReSample->m_M);

		/* 注意：这里要加上上次缓冲区中的残留 */
		if( hReSample->m_iRes > 0 )
			nOutputSample += hReSample->m_L;
	}

	return nOutputSample;
}

/* 输入输出sample样点数，而非字节数 */
ivStatus ivCall ReSample(PRESAMPLE hReSample, ivPInt16 pInputPoint, ivPInt16 pOutputPoint, ivPInt32 nInputSize, ivPInt32 nOutputSize)
{
	ivInt32 nInputSample, nOutputSample, nOutSize;
	ivInt32 nInblock, nOutblock;
	ivPInt16 pInput16  = ivNull;
	ivPInt16 pOutput16 = ivNull;
	ivPInt16 pPrePCM16 = ivNull;

	ivInt32	 k = 0; /* 滤波器系数下标 */
	ivInt32 i = 0; /* 输入Sample下标 */
	ivInt32 m = 0; /* 输出Sample下标 */
	ivInt32 nMove	= 0;
	ivInt32 nTotal= 0;
	ivInt32 nSize;

	nInputSample = *nInputSize;
	nOutputSample = *nOutputSize;

	ivAssert(hReSample != ivNull && pInputPoint != ivNull && pOutputPoint != ivNull && nInputSize != ivNull && nOutputSize != ivNull);
	/* 参数检测 */
	if ( pOutputPoint == ivNull || pInputPoint == ivNull || (nInputSample < 0) || (nOutputSample < 0))
	{
		return ivErr_InvArg;
	}
	if ( hReSample->m_L == hReSample->m_M )
	{
		nOutSize = ivMin(nInputSample, nOutputSample);
		memcpy(pOutputPoint, pInputPoint, nSize << 1);
		*nInputSize = nOutSize;
		*nOutputSize = nOutSize;
		return  ivErr_OK;
	}
	else if (hReSample->m_L < hReSample->m_M)  //降采样，
	{
		if (nOutputSample < hReSample->m_L)
		{
			pPrePCM16 = hReSample->m_pPrePCM;
			pInput16  = pInputPoint;
			pPrePCM16 += hReSample->m_K + hReSample->m_iRes;
			/* Header */
			nMove = hReSample->m_nPrevBuf - hReSample->m_K - hReSample->m_iRes;
			if( nMove > nInputSample )
				nMove = nInputSample;
			memcpy(pPrePCM16, pInput16, nMove<<1);

			*nOutputSize = 0;
			*nInputSize = nMove;
			return  ivErr_OK;
		}
		if ((hReSample->m_iRes + nInputSample) < hReSample->m_M)
		{
			pPrePCM16 = hReSample->m_pPrePCM;
			pInput16  = pInputPoint;
			pPrePCM16 += hReSample->m_K + hReSample->m_iRes;
			/* Header */
			nMove = hReSample->m_nPrevBuf - hReSample->m_K - hReSample->m_iRes;
			if( nMove > nInputSample )
				nMove = nInputSample;
			memcpy(pPrePCM16, pInput16, nMove<<1);
			pPrePCM16 -= hReSample->m_iRes;

			*nOutputSize = 0;
			*nInputSize = nMove;
			return  ivErr_OK;
		}
		nInblock = (hReSample->m_iRes + nInputSample)/hReSample->m_M;
		nOutblock = nOutputSample/ hReSample->m_L;
		nOutblock = ivMin(nInblock, nOutblock);
		nOutSize = nOutblock*hReSample->m_L;
		*nOutputSize = nOutSize;
		nSize = nOutblock*hReSample->m_M;
		if (hReSample->m_iRes >= nSize)
		{
			pPrePCM16 = hReSample->m_pPrePCM;
			pInput16  = pInputPoint;
			pPrePCM16 += hReSample->m_K + hReSample->m_iRes;
			/* Header */
			nMove = hReSample->m_nPrevBuf - hReSample->m_K - hReSample->m_iRes;
			if( nMove > nInputSample )
				nMove = nInputSample;
			memcpy(pPrePCM16, pInput16, nMove<<1);
			*nInputSize = nMove;

			pPrePCM16 -= hReSample->m_iRes;
			pOutput16 = (ivPInt16)pOutputPoint;
			nTotal = hReSample->m_iRes+nMove;
			for( i = 0; ((nTotal-i) >= hReSample->m_M)&&(m < nOutSize); )
			{
				ivPInt16	pCoeff = hReSample->m_pCoeff;
				ivPInt		piStep = hReSample->m_piStep;
				ivInt j = 0;
				for( j = 0; j < hReSample->m_L; ++ j )
				{
					ivInt32  s = 0;
					ivPInt16 pData = pPrePCM16;
					pPrePCM16 += *piStep;
					i += *piStep++;
					for( k=0; k < hReSample->m_K; ++k )
					{
						s += *pData-- * *pCoeff++;
					}
					s >>= 15;
					s *= hReSample->m_fGain;
					s = SATURATE16(s);
					pOutput16[m++] = (ivInt16)(s);
				}
			}
			i -= hReSample->m_iRes;

			/* Tail 保存未处理样本和滤波样本在hReSample->m_pPrePCM中 */
			hReSample->m_iRes = nMove-i;
			pPrePCM16 -= hReSample->m_K;
			memcpy(hReSample->m_pPrePCM, pPrePCM16, (hReSample->m_K+hReSample->m_iRes)<<1);

			*nInputSize = nMove;
			return ivErr_OK;
		}
		else
		{
			pPrePCM16 = hReSample->m_pPrePCM;
			pInput16  = pInputPoint;
			pPrePCM16 += hReSample->m_K + hReSample->m_iRes;

			/* Header */
			nMove = hReSample->m_nPrevBuf - hReSample->m_K - hReSample->m_iRes;
			if ((nMove+hReSample->m_iRes) > nSize)
			{
				if( nMove > nInputSample )
					nMove = nInputSample;
				memcpy(pPrePCM16, pInput16, nMove<<1);
				*nInputSize = nMove;

				pPrePCM16 -= hReSample->m_iRes;
				pOutput16 = (ivPInt16)pOutputPoint;
				nTotal = hReSample->m_iRes+nMove;
				for( i = 0; ((nTotal-i) >= hReSample->m_M)&&(m < nOutSize); )
				{
					ivPInt16	pCoeff = hReSample->m_pCoeff;
					ivPInt		piStep = hReSample->m_piStep;
					ivInt j = 0;
					for( j = 0; j < hReSample->m_L; ++ j )
					{
						ivInt32  s = 0;
						ivPInt16 pData = pPrePCM16;
						pPrePCM16 += *piStep;
						i += *piStep++;
						for( k=0; k < hReSample->m_K; ++k )
						{
							s += *pData-- * *pCoeff++;
						}
						s >>= 15;
						s *= hReSample->m_fGain;
						s = SATURATE16(s);
						pOutput16[m++] = (ivInt16)(s);
					}
				}
				i -= hReSample->m_iRes;

				/* Tail 保存未处理样本和滤波样本在hReSample->m_pPrePCM中 */
				hReSample->m_iRes = nMove-i;
				pPrePCM16 -= hReSample->m_K;
				memcpy(hReSample->m_pPrePCM, pPrePCM16, (hReSample->m_K+hReSample->m_iRes)<<1);
				*nInputSize = nMove;
				return ivErr_OK;
			}
			else
			{
				memcpy(pPrePCM16, pInput16, nMove<<1);
				pPrePCM16 -= hReSample->m_iRes;
				pOutput16 = (ivPInt16)pOutputPoint;
				nTotal = hReSample->m_iRes+nMove;
				for( i = 0; ((nTotal-i)>= hReSample->m_M)&&(m < nOutSize); )
				{
					ivPInt16	pCoeff = hReSample->m_pCoeff;
					ivPInt		piStep = hReSample->m_piStep;
					ivInt j = 0;
					for( j = 0; j < hReSample->m_L; ++ j )
					{
						ivInt32  s = 0;
						ivPInt16 pData = pPrePCM16;
						pPrePCM16 += *piStep;
						i += *piStep++;
						for( k=0; k < hReSample->m_K; ++k )
						{
							s += *pData-- * *pCoeff++;
						}
						s >>= 15;
						s *= hReSample->m_fGain;
						s = SATURATE16(s);
						pOutput16[m++] = (ivInt16)(s);
					}
				}
				i -= hReSample->m_iRes;
				/* Main  */
				for( ; ((nInputSample-i) >= hReSample->m_M)&&(m < nOutSize); )
				{
					ivPInt16	pCoeff = hReSample->m_pCoeff;
					ivPInt		piStep = hReSample->m_piStep;
					ivInt j = 0;
					for( j = 0; j < hReSample->m_L; ++ j )
					{
						ivInt32  s = 0;
						ivPInt16 pData = pInput16+i;
						i += *piStep++;
						for( k=0; k < hReSample->m_K; ++ k)
						{
							s += *pData-- * *pCoeff++;
						}
						s >>= 15;
						s *= hReSample->m_fGain;
						s = SATURATE16(s);
						pOutput16[m++] = (ivInt16)(s);
					}
				}
				/* Tail 保存未处理样本和滤波样本在hReSample->m_pPrePCM中 */
				hReSample->m_iRes = nInputSample - i;
				if (hReSample->m_iRes > hReSample->m_nPrevBuf - hReSample->m_K)
				{
					hReSample->m_iRes = hReSample->m_nPrevBuf - hReSample->m_K;
				}
				if ( i >= hReSample->m_K )
				{
					ivPInt16 pData = pInput16+i-hReSample->m_K;
					memcpy(hReSample->m_pPrePCM, pData, (hReSample->m_iRes+hReSample->m_K)<<1);
				}
				else
				{
					pPrePCM16 -= (hReSample->m_K-i);
					memcpy(hReSample->m_pPrePCM, pPrePCM16, (hReSample->m_K-i)<<1);
					pPrePCM16 = hReSample->m_pPrePCM + (hReSample->m_K-i);
					memcpy(pPrePCM16, pInput16, (hReSample->m_iRes + i)<<1);
				}
				*nInputSize = hReSample->m_iRes+i;
				return  ivErr_OK;
			}
		}
	}
	else
	{
		if (nOutputSample < hReSample->m_L)
		{
			pPrePCM16 = hReSample->m_pPrePCM;
			pInput16  = pInputPoint;
			pPrePCM16 += hReSample->m_K + hReSample->m_iRes;
			/* Header */
			nMove = hReSample->m_nPrevBuf - hReSample->m_K - hReSample->m_iRes;
			if( nMove > nInputSample )
				nMove = nInputSample;
			memcpy(pPrePCM16, pInput16, nMove<<1);

			*nOutputSize = 0;
			*nInputSize = nMove;
			return  ivErr_OK;
		}
		if ((hReSample->m_iRes + nInputSample) < hReSample->m_M)
		{
			pPrePCM16 = hReSample->m_pPrePCM;
			pInput16  = pInputPoint;
			pPrePCM16 += hReSample->m_K + hReSample->m_iRes;
			/* Header */
			nMove = hReSample->m_nPrevBuf - hReSample->m_K - hReSample->m_iRes;
			if( nMove > nInputSample )
				nMove = nInputSample;
			memcpy(pPrePCM16, pInput16, nMove<<1);

			*nOutputSize = 0;
			*nInputSize = nMove;
			return  ivErr_OK;
		}
		nInblock = (hReSample->m_iRes + nInputSample)/hReSample->m_M;
		nOutblock = nOutputSample/ hReSample->m_L;
		nOutblock = ivMin(nInblock, nOutblock);
		nOutSize = nOutblock*hReSample->m_L;
		*nOutputSize = nOutSize;
		nSize = nOutblock*hReSample->m_M;
		if (hReSample->m_iRes >= nSize)
		{
			pPrePCM16 = hReSample->m_pPrePCM;
			pInput16  = pInputPoint;
			pPrePCM16 += hReSample->m_K + hReSample->m_iRes;
			/* Header */
			nMove = hReSample->m_nPrevBuf - hReSample->m_K - hReSample->m_iRes;
			if( nMove > nInputSample )
				nMove = nInputSample;
			memcpy(pPrePCM16, pInput16, nMove<<1);
			*nInputSize = nMove;

			pPrePCM16 -= hReSample->m_iRes;
			pOutput16 = (ivPInt16)pOutputPoint;
			nTotal = hReSample->m_iRes+nMove;
			for( i = 0; ((nTotal-i) >= hReSample->m_M)&&(m < nOutSize); )
			{
				ivPInt16	pCoeff = hReSample->m_pCoeff;
				ivPInt		piStep = hReSample->m_piStep;
				ivInt j = 0;
				for( j = 0; j < hReSample->m_L; ++ j )
				{
					ivInt32  s = 0;
					ivPInt16 pData = pPrePCM16;
					pPrePCM16 += *piStep;
					i += *piStep++;
					for( k=0; k < hReSample->m_K; ++k )
					{
						s += *pData-- * *pCoeff++;
					}
					s >>= 15;
					s *= hReSample->m_fGain;
					s = SATURATE16(s);
					pOutput16[m++] = (ivInt16)(s);
				}
			}
			i -= hReSample->m_iRes;

			/* Tail 保存未处理样本和滤波样本在hReSample->m_pPrePCM中 */
			hReSample->m_iRes = nMove-i;
			pPrePCM16 -= hReSample->m_K;
			memcpy(hReSample->m_pPrePCM, pPrePCM16, (hReSample->m_K+hReSample->m_iRes)<<1);

			*nInputSize = nMove;
			return ivErr_OK;
		}
		else
		{
			pPrePCM16 = hReSample->m_pPrePCM;
			pInput16  = pInputPoint;
			pPrePCM16 += hReSample->m_K + hReSample->m_iRes;

			/* Header */
			nMove = hReSample->m_nPrevBuf - hReSample->m_K - hReSample->m_iRes;
			if ((nMove + hReSample->m_iRes) > nSize)
			{
				if( nMove > nInputSample )
					nMove = nInputSample;
				memcpy(pPrePCM16, pInput16, nMove<<1);
				*nInputSize = nMove;

				pPrePCM16 -= hReSample->m_iRes;
				pOutput16 = (ivPInt16)pOutputPoint;
				nTotal = hReSample->m_iRes+nMove;
				for( i = 0; ((nTotal-i) >= hReSample->m_M)&&(m < nOutSize); )
				{
					ivPInt16	pCoeff = hReSample->m_pCoeff;
					ivPInt		piStep = hReSample->m_piStep;
					ivInt j = 0;
					for( j = 0; j < hReSample->m_L; ++ j )
					{
						ivInt32  s = 0;
						ivPInt16 pData = pPrePCM16;
						pPrePCM16 += *piStep;
						i += *piStep++;
						for( k=0; k < hReSample->m_K; ++k )
						{
							s += *pData-- * *pCoeff++;
						}
						s >>= 15;
						s *= hReSample->m_fGain;
						s = SATURATE16(s);
						pOutput16[m++] = (ivInt16)(s);
					}
				}
				i -= hReSample->m_iRes;

				/* Tail 保存未处理样本和滤波样本在hReSample->m_pPrePCM中 */
				hReSample->m_iRes = nMove-i;
				pPrePCM16 -= hReSample->m_K;
				memcpy(hReSample->m_pPrePCM, pPrePCM16, (hReSample->m_K+hReSample->m_iRes)<<1);

				*nInputSize = nMove;
				return ivErr_OK;
			}
			else
			{
				memcpy(pPrePCM16, pInput16, nMove<<1);
				pPrePCM16 -= hReSample->m_iRes;
				pOutput16 = (ivPInt16)pOutputPoint;
				nTotal = hReSample->m_iRes+nMove;
				for( i = 0; ((nTotal-i) >= hReSample->m_M)&&(m < nOutSize); )
				{
					ivPInt16	pCoeff = hReSample->m_pCoeff;
					ivPInt		piStep = hReSample->m_piStep;
					ivInt j = 0;
					for( j = 0; j < hReSample->m_L; ++ j )
					{
						ivInt32  s = 0;
						ivPInt16 pData = pPrePCM16;
						pPrePCM16 += *piStep;
						i += *piStep++;
						for( k=0; k < hReSample->m_K; ++k )
						{
							s += *pData-- * *pCoeff++;
						}
						s >>= 15;
						s *= hReSample->m_fGain;
						s = SATURATE16(s);
						pOutput16[m++] = (ivInt16)(s);
					}
				}
				i -= hReSample->m_iRes;
				/* Main  */
				for( ; ((nInputSample-i) >= hReSample->m_M)&&(m < nOutSize); )
				{
					ivPInt16	pCoeff = hReSample->m_pCoeff;
					ivPInt		piStep = hReSample->m_piStep;
					ivInt j = 0;
					for( j = 0; j < hReSample->m_L; ++ j )
					{
						ivInt32  s = 0;
						ivPInt16 pData = pInput16+i;
						i += *piStep++;
						for( k=0; k < hReSample->m_K; ++ k)
						{
							s += *pData-- * *pCoeff++;
						}
						s >>= 15;
						s *= hReSample->m_fGain;
						s = SATURATE16(s);
						pOutput16[m++] = (ivInt16)(s);
					}
				}
				/* Tail 保存未处理样本和滤波样本在hReSample->m_pPrePCM中 */
				hReSample->m_iRes = nInputSample - i;
				if (hReSample->m_iRes > hReSample->m_nPrevBuf - hReSample->m_K)
				{
					hReSample->m_iRes = hReSample->m_nPrevBuf - hReSample->m_K;
				}
				if ( i >= hReSample->m_K )
				{
					ivPInt16 pData = pInput16+i-hReSample->m_K;
					memcpy(hReSample->m_pPrePCM, pData, (hReSample->m_iRes+hReSample->m_K)<<1);
				}
				else
				{
					pPrePCM16 -= (hReSample->m_K-i);
					memcpy(hReSample->m_pPrePCM, pPrePCM16, (hReSample->m_K-i)<<1);
					pPrePCM16 = hReSample->m_pPrePCM + (hReSample->m_K-i);
					memcpy(pPrePCM16, pInput16, (hReSample->m_iRes + i)<<1);
				}
				*nInputSize = hReSample->m_iRes+i;
				return  ivErr_OK;
			}
		}
	}

	/* 累计输入输出Sample点 */
	/*hReSample->m_ix += nInputSample;
	hReSample->m_iy += m;*/

	return m;
}


