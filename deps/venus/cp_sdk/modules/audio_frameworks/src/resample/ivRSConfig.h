
/******************************************************************************/
/*  设置采样率支持，支持采样率范围(6K,8K,11K,12K,16K,22K,24K,32K,44K,48K)     */
/*  设置宏RESAMPLE_SUPPORT_ALL，支持所有采样率转换                            */
/*  如果只支持特定采样率转换，需要取消宏RESAMPLE_SUPPORT_ALL并设置相应宏      */
/*  比如，设置16K转22K的宏为RESAMPLE_SUPPORT_16KTO22K                         */
/*  而22K转16K的宏为RESAMPLE_SUPPORT_22KTO16K                                 */
/******************************************************************************/
#define RESAMPLE_SUPPORT_ALL
/* #define RESAMPLE_SUPPORT_16KTO22K */
/* #define RESAMPLE_SUPPORT_22KTO16K */



/* 以下是不可配置的宏 */

#if defined(RESAMPLE_SUPPORT_6KTO8K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_4	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_6KTO8K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_6KTO11K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_6
#undef ivFilterCoef_6
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_6	1
#endif /* defined(RESAMPLE_SUPPORT_6KTO11K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_6KTO12K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_2	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_6KTO12K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_6KTO16K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_8
#undef ivFilterCoef_8
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_8	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_6KTO16K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_6KTO22K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_6KTO22K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_6KTO24K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_4	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_6KTO24K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_6KTO32K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_16
#undef ivFilterCoef_16
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_16	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_6KTO32K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_6KTO44K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_22
#undef ivFilterCoef_22
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_22	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_6KTO44K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_6KTO48K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_8
#undef ivFilterCoef_8
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_8	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_6KTO48K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_8KTO6K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_4	1
#endif /* defined(RESAMPLE_SUPPORT_8KTO6K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_8KTO11K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_8
#undef ivFilterCoef_8
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_8	1
#endif /* defined(RESAMPLE_SUPPORT_8KTO11K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_8KTO12K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_2	1
#endif /* defined(RESAMPLE_SUPPORT_8KTO12K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_8KTO16K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_2	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_8KTO16K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_8KTO22K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_4	1
#endif /* defined(RESAMPLE_SUPPORT_8KTO22K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_8KTO24K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_8KTO24K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_8KTO32K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_4	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_8KTO32K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_8KTO44K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_2	1
#endif /* defined(RESAMPLE_SUPPORT_8KTO44K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_8KTO48K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_6
#undef ivFilterCoef_6
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_6	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_8KTO48K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_11KTO6K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_6
#undef ivFilterCoef_6
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_6	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_11KTO6K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_11KTO8K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_8
#undef ivFilterCoef_8
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_8	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_11KTO8K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_11KTO12K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_12
#undef ivFilterCoef_12
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_12	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_11KTO12K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_11KTO16K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_16
#undef ivFilterCoef_16
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_16	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_11KTO16K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_11KTO22K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_2	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_11KTO22K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_11KTO24K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_24
#undef ivFilterCoef_24
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_24	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_11KTO24K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_11KTO32K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_32
#undef ivFilterCoef_32
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_32	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_11KTO32K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_11KTO44K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_4	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_11KTO44K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_11KTO48K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_48
#undef ivFilterCoef_48
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_48	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_11KTO48K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_12KTO6K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_2	1
#endif /* defined(RESAMPLE_SUPPORT_12KTO6K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_12KTO8K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_2	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_12KTO8K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_12KTO11K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_12
#undef ivFilterCoef_12
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_12	1
#endif /* defined(RESAMPLE_SUPPORT_12KTO11K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_12KTO16K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_4	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_12KTO16K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_12KTO22K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_6
#undef ivFilterCoef_6
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_6	1
#endif /* defined(RESAMPLE_SUPPORT_12KTO22K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_12KTO24K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_2	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_12KTO24K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_12KTO32K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_8
#undef ivFilterCoef_8
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_8	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_12KTO32K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_12KTO44K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_12KTO44K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_12KTO48K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_4	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_12KTO48K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_16KTO6K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_8
#undef ivFilterCoef_8
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_8	1
#endif /* defined(RESAMPLE_SUPPORT_16KTO6K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_16KTO8K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_2	1
#endif /* defined(RESAMPLE_SUPPORT_16KTO8K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_16KTO11K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_16
#undef ivFilterCoef_16
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_16	1
#endif /* defined(RESAMPLE_SUPPORT_16KTO11K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_16KTO12K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_4	1
#endif /* defined(RESAMPLE_SUPPORT_16KTO12K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_16KTO22K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_8
#undef ivFilterCoef_8
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_8	1
#endif /* defined(RESAMPLE_SUPPORT_16KTO22K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_16KTO24K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_2	1
#endif /* defined(RESAMPLE_SUPPORT_16KTO24K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_16KTO32K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_2	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_16KTO32K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_16KTO44K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_4	1
#endif /* defined(RESAMPLE_SUPPORT_16KTO44K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_16KTO48K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_16KTO48K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_22KTO6K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_22KTO6K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_22KTO8K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_4	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_22KTO8K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_22KTO11K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_2	1
#endif /* defined(RESAMPLE_SUPPORT_22KTO11K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_22KTO12K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_6
#undef ivFilterCoef_6
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_6	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_22KTO12K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_22KTO16K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_8
#undef ivFilterCoef_8
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_8	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_22KTO16K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_22KTO24K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_12
#undef ivFilterCoef_12
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_12	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_22KTO24K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_22KTO32K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_16
#undef ivFilterCoef_16
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_16	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_22KTO32K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_22KTO44K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_2	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_22KTO44K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_22KTO48K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_24
#undef ivFilterCoef_24
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_24	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_22KTO48K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_24KTO6K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_4	1
#endif /* defined(RESAMPLE_SUPPORT_24KTO6K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_24KTO8K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_24KTO8K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_24KTO11K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_24
#undef ivFilterCoef_24
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_24	1
#endif /* defined(RESAMPLE_SUPPORT_24KTO11K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_24KTO12K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_2	1
#endif /* defined(RESAMPLE_SUPPORT_24KTO12K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_24KTO16K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_2	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_24KTO16K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_24KTO22K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_12
#undef ivFilterCoef_12
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_12	1
#endif /* defined(RESAMPLE_SUPPORT_24KTO22K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_24KTO32K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_4	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_24KTO32K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_24KTO44K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_6
#undef ivFilterCoef_6
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_6	1
#endif /* defined(RESAMPLE_SUPPORT_24KTO44K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_24KTO48K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#define ivFilterCoef_2	1
#define ivFilterCoef_1	1
#endif /* defined(RESAMPLE_SUPPORT_24KTO48K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_32KTO6K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_16
#undef ivFilterCoef_16
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_16	1
#endif /* defined(RESAMPLE_SUPPORT_32KTO6K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_32KTO8K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_4	1
#endif /* defined(RESAMPLE_SUPPORT_32KTO8K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_32KTO11K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_32
#undef ivFilterCoef_32
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_32	1
#endif /* defined(RESAMPLE_SUPPORT_32KTO11K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_32KTO12K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_8
#undef ivFilterCoef_8
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_8	1
#endif /* defined(RESAMPLE_SUPPORT_32KTO12K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_32KTO16K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_2	1
#endif /* defined(RESAMPLE_SUPPORT_32KTO16K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_32KTO22K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_16
#undef ivFilterCoef_16
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_16	1
#endif /* defined(RESAMPLE_SUPPORT_32KTO22K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_32KTO24K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_4	1
#endif /* defined(RESAMPLE_SUPPORT_32KTO24K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_32KTO44K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_8
#undef ivFilterCoef_8
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_8	1
#endif /* defined(RESAMPLE_SUPPORT_32KTO44K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_32KTO48K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_2	1
#endif /* defined(RESAMPLE_SUPPORT_32KTO48K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_44KTO6K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_22
#undef ivFilterCoef_22
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_22	1
#endif /* defined(RESAMPLE_SUPPORT_44KTO6K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_44KTO8K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_2	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_44KTO8K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_44KTO11K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_4	1
#endif /* defined(RESAMPLE_SUPPORT_44KTO11K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_44KTO12K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_3	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_44KTO12K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_44KTO16K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_4	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_44KTO16K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_44KTO22K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_2	1
#endif /* defined(RESAMPLE_SUPPORT_44KTO22K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_44KTO24K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_6
#undef ivFilterCoef_6
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_6	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_44KTO24K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_44KTO32K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_8
#undef ivFilterCoef_8
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_8	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_44KTO32K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_44KTO48K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_12
#undef ivFilterCoef_12
#endif
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#define ivFilterCoef_12	1
#define ivFilterCoef_11	1
#endif /* defined(RESAMPLE_SUPPORT_44KTO48K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_48KTO6K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_8
#undef ivFilterCoef_8
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_8	1
#endif /* defined(RESAMPLE_SUPPORT_48KTO6K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_48KTO8K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_6
#undef ivFilterCoef_6
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_6	1
#endif /* defined(RESAMPLE_SUPPORT_48KTO8K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_48KTO11K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_48
#undef ivFilterCoef_48
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_48	1
#endif /* defined(RESAMPLE_SUPPORT_48KTO11K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_48KTO12K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_4
#undef ivFilterCoef_4
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_4	1
#endif /* defined(RESAMPLE_SUPPORT_48KTO12K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_48KTO16K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_48KTO16K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_48KTO22K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_24
#undef ivFilterCoef_24
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_24	1
#endif /* defined(RESAMPLE_SUPPORT_48KTO22K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_48KTO24K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_1
#undef ivFilterCoef_1
#endif
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#define ivFilterCoef_1	1
#define ivFilterCoef_2	1
#endif /* defined(RESAMPLE_SUPPORT_48KTO24K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_48KTO32K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_2
#undef ivFilterCoef_2
#endif
#ifdef ivFilterCoef_3
#undef ivFilterCoef_3
#endif
#define ivFilterCoef_2	1
#define ivFilterCoef_3	1
#endif /* defined(RESAMPLE_SUPPORT_48KTO32K) || defined(RESAMPLE_SUPPORT_ALL) */

#if defined(RESAMPLE_SUPPORT_48KTO44K) || defined(RESAMPLE_SUPPORT_ALL)
#ifdef ivFilterCoef_11
#undef ivFilterCoef_11
#endif
#ifdef ivFilterCoef_12
#undef ivFilterCoef_12
#endif
#define ivFilterCoef_11	1
#define ivFilterCoef_12	1
#endif /* defined(RESAMPLE_SUPPORT_48KTO44K) || defined(RESAMPLE_SUPPORT_ALL) */

