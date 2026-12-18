#ifndef _CV_TYPES_H_
#define _CV_TYPES_H_

#include <stdint.h>
#include <assert.h>

#ifndef CV_TYPES_DEF
#define CV_TYPES_DEF

typedef enum _cv_errors_t
{
    CV_OK = 0,
    CV_ERR = -10000,
    CV_INVALID_API_ERR = -10001,
    CV_INVALID_PARAM_ERR = -10002,
    CV_INT_TIMEOUT_ERR = -10003,
    CV_INVALID_CH_ERR = -10004,
    CV_NULL_CH_ERR = -10005,
    CV_BUSY_CH_ERR = -10006,
} cv_errors_t;

typedef enum _cv_pixelfmt_t
{
    CV_PIXELFMT_YUV422_Y0CbY1Cr = 0x1<<0,
    CV_PIXELFMT_YUV422_CbY0CrY1,
    CV_PIXELFMT_YUV422_Y0CrY1Cb,
    CV_PIXELFMT_YUV422_CrY0CbY1,

    CV_PIXELFMT_YUV420_Y0CbY1 = 0x1<<4,
    CV_PIXELFMT_YUV420_CbY0Y1,
    CV_PIXELFMT_YUV420_Y0Y1Cb,

    CV_PIXELFMT_YUV444_Y0CbCr = 0x1<<8,

    CV_PIXELFMT_RGB888 = 0x1<<12,
    CV_PIXELFMT_BGR888,

    CV_PIXELFMT_ARGB8888 = 0x1<<16,
    CV_PIXELFMT_ABGR8888,

    CV_PIXELFMT_GRAY = 0x1<<20,
    CV_PIXELFMT_NONE,
} cv_pixelfmt_t;

typedef enum _cv_rotate_type_t 
{
    CV_ROTATE_90_CLOCKWISE,
    CV_ROTATE_90_COUNTERCLOCKWISE,
} cv_rotate_type_t;

typedef enum _cv_resize_naive_type_t
{
    CV_RESIZE_NAIVE_ZOOMOUT_4,
    CV_RESIZE_NAIVE_ZOOMOUT_3,
    CV_RESIZE_NAIVE_ZOOMOUT_2,
}cv_resize_naive_type_t;

#if defined(WIN32) || defined(linux)
#define CV_API_SIM(api) api
#define CV_LOG printf
#define CV_ASSERT assert
#else 
#define CV_API_SIM(api) cv_##api##_sim
#define CV_LOG 
#define CV_ASSERT assert
#endif 

#endif  //CV_TYPES_DEF

#endif //_CV_TYPES_H_