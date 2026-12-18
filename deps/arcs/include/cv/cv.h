#ifndef _CV_H_
#define _CV_H_

#include "cv_types.h"
#include "cv_version.h"

uint32_t cv_version();

int32_t cv_init();
void    cv_unint();
int32_t cv_select_ch(uint32_t ch_0, uint32_t ch_1); // 6-9
int32_t cv_release_ch();

int32_t cv_cvtcolor(const void *src, void *dst, void* temp, cv_pixelfmt_t i_pixelfmt, cv_pixelfmt_t o_pixelfmt, uint32_t w, uint32_t h);
int32_t cv_rotate(const void* src, void* dst, void* temp, cv_pixelfmt_t i_pixelfmt, uint32_t w, uint32_t h, cv_rotate_type_t rotate_type);
int32_t cv_crop(const void* src, void* dst, void* temp, cv_pixelfmt_t i_pixelfmt, uint32_t w, uint32_t h, uint32_t roi_x, uint32_t roi_y, uint32_t roi_w, uint32_t roi_h);

int32_t cv_rotate_cvtcolor(const void* src, void* dst, void* temp, cv_pixelfmt_t i_pixelfmt, cv_pixelfmt_t o_pixelfmt, uint32_t w, uint32_t h, cv_rotate_type_t rotate_type);
int32_t cv_crop_cvtcolor(const void* src, void* dst, void* temp, cv_pixelfmt_t i_pixelfmt, cv_pixelfmt_t o_pixelfmt, uint32_t w, uint32_t h, uint32_t roi_x, uint32_t roi_y, uint32_t roi_w, uint32_t roi_h);

#endif //_CV_H_