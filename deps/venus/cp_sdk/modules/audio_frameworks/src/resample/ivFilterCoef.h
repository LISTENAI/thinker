
#ifndef __FILTERCOEF_H__
#define __FILTERCOEF_H__

// #include "ivCommon.h"
#include "ivDefine.h"
#include "ivPlatform.h"
#include "ivRSConfig.h"


#ifdef __cplusplus
extern "C" {
#endif

/* 
* Filter Type: Lowpass
* Design Method: FIR
* Window: Kaiser
* Beta: 6
* Specify order: 24
* Fc: 1/2
*/
#if defined(ivFilterCoef_2) && ivFilterCoef_2
/* Q15 */ivExtern ivConst ivInt16 G_FILTERCOEF_2[25];
#endif /* defined(ivFilterCoef_2) && ivFilterCoef_2 */

/* 
* Filter Type: Lowpass
* Design Method: FIR
* Window: Kaiser
* Beta: 6
* Specify order: 36
* Fc: 1/3
*/
#if defined(ivFilterCoef_3) && ivFilterCoef_3
/* Q15 */ivExtern ivConst ivInt16 G_FILTERCOEF_3[37];
#endif /* defined(ivFilterCoef_3) && ivFilterCoef_3 */

/* 
* Filter Type: Lowpass
* Design Method: FIR
* Window: Kaiser
* Beta: 6
* Specify order: 48
* Fc: 1/4
*/
#if defined(ivFilterCoef_4) && ivFilterCoef_4
/* Q15 */ivExtern ivConst ivInt16 G_FILTERCOEF_4[49];
#endif /* defined(ivFilterCoef_4) && ivFilterCoef_4 */

/* 
* Filter Type: Lowpass
* Design Method: FIR
* Window: Kaiser
* Beta: 6
* Specify order: 72
* Fc: 1/6
*/
#if defined(ivFilterCoef_6) && ivFilterCoef_6
/* Q15 */ivExtern ivConst ivInt16 G_FILTERCOEF_6[73];
#endif /* defined(ivFilterCoef_6) && ivFilterCoef_6 */

/* 
* Filter Type: Lowpass
* Design Method: FIR
* Window: Kaiser
* Beta: 6
* Specify order: 96
* Fc: 1/8
*/
#if defined(ivFilterCoef_8) && ivFilterCoef_8
/* Q15 */ivExtern ivConst ivInt16 G_FILTERCOEF_8[97];
#endif /* defined(ivFilterCoef_8) && ivFilterCoef_8 */

/* 
* Filter Type: Lowpass
* Design Method: FIR
* Window: Kaiser
* Beta: 6
* Specify order: 132
* Fc: 1/11
*/
#if defined(ivFilterCoef_11) && ivFilterCoef_11
/* Q15 */ivExtern ivConst ivInt16 G_FILTERCOEF_11[133];
#endif /* defined(ivFilterCoef_11) && ivFilterCoef_11 */

/* 
* Filter Type: Lowpass
* Design Method: FIR
* Window: Kaiser
* Beta: 6
* Specify order: 144
* Fc: 1/12
*/
#if defined(ivFilterCoef_12) && ivFilterCoef_12
/* Q15 */ivExtern ivConst ivInt16 G_FILTERCOEF_12[145];
#endif /* defined(ivFilterCoef_12) && ivFilterCoef_12 */

/* 
* Filter Type: Lowpass
* Design Method: FIR
* Window: Kaiser
* Beta: 6
* Specify order: 192
* Fc: 1/16
*/
#if defined(ivFilterCoef_16) && ivFilterCoef_16
/* Q15 */ivExtern ivConst ivInt16 G_FILTERCOEF_16[193];
#endif /* defined(ivFilterCoef_16) && ivFilterCoef_16 */

/* 
* Filter Type: Lowpass
* Design Method: FIR
* Window: Kaiser
* Beta: 6
* Specify order: 264
* Fc: 1/22
*/
#if defined(ivFilterCoef_22) && ivFilterCoef_22
/* Q15 */ivExtern ivConst ivInt16 G_FILTERCOEF_22[265];
#endif /* defined(ivFilterCoef_22) && ivFilterCoef_22 */

/* 
* Filter Type: Lowpass
* Design Method: FIR
* Window: Kaiser
* Beta: 6
* Specify order: 288
* Fc: 1/24
*/
#if defined(ivFilterCoef_24) && ivFilterCoef_24
/* Q15 */ivExtern ivConst ivInt16 G_FILTERCOEF_24[289];
#endif /* defined(ivFilterCoef_24) && ivFilterCoef_24 */

/* 
* Filter Type: Lowpass
* Design Method: FIR
* Window: Kaiser
* Beta: 6
* Specify order: 256
* Fc: 1/32
*/
#if defined(ivFilterCoef_32) && ivFilterCoef_32
/* Q15 */ivExtern ivConst ivInt16 G_FILTERCOEF_32[257];
#endif /* defined(ivFilterCoef_32) && ivFilterCoef_32 */

/* 
* Filter Type: Lowpass
* Design Method: FIR
* Window: Kaiser
* Beta: 6
* Specify order: 384
* Fc: 1/48
*/
#if defined(ivFilterCoef_48) && ivFilterCoef_48
/* Q15 */ivExtern ivConst ivInt16 G_FILTERCOEF_48[385];
#endif /* defined(ivFilterCoef_48) && ivFilterCoef_48 */

/* 截止频率 */
ivExtern ivConst int G_Fc[];

/* 滤波器长度 */
ivExtern ivConst int G_N[];

/* 预存的滤波器 */
ivExtern ivConst ivPCInt16 G_FILTERCOEF[];

/* 预存滤波器个数 */
ivExtern ivConst int G_FILTER_NUM;

/* 滤波器最大阶数N */
#define FILTER_MAX_N (385)		/* !!!这个值可以根据实际的转采样支持情况手工修改，具体值为G_FILTERCOEF_XXX[YYY]中YYY的最大值 */

/* 滤波器最大空间 */
#define FILTER_MAX_BUFFSIZE (433)		/* !!!这个值可以根据实际的转采样支持情况手工修改，具体值为G_FILTERCOEF_XXX[YYY]中XXX+YYY的最大值 */

/* 子滤波器最大阶数K */
#define FILTER_MAX_K (24)

/* 滤波器最大插值L */
#define FILTER_MAX_L (48)		/* !!!这个值可以根据实际的转采样支持情况手工修改，具体值为G_FILTERCOEF_XXX[YYY]中XXX的最大值 */

/* 滤波器最大抽取M */
#define FILTER_MAX_M (48)		/* !!!这个值可以根据实际的转采样支持情况手工修改，具体值为G_FILTERCOEF_XXX[YYY]中XXX的最大值 */



#ifdef __cplusplus
}
#endif



#endif /* __FILTERCOEF_H__ */