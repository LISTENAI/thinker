#pragma once

#include <zephyr/sys/util_macro.h>
#include <zephyr/toolchain.h>
#include <zephyr/types.h>

typedef struct {
	float fd_face_detect_thres;
	float fd_face_detect_pixesize;
	float fd_face_detect_probthres;
	float fd_face_detect_nsmthres;
	float fd_face_align_thres;
	float fd_face_align_yawthres;
	float fd_face_align_pitchthres;
	float fd_face_align_rollthres;
	float fd_face_verify_thres;
	float fd_face_verify_regu_a;
	float fd_face_verify_regu_b;
	float fd_anti_spoofing_enlarge_scale;
	float fd_anti_spoofing_thres;
	uint32_t fd_face_transpose;
} __packed fd_gcl_params_t;

typedef struct {
	float *feature;
	uint32_t feature_dim;
} fd_gcl_feature_t;

#define FD_CB_EVENT_STARTED	  BIT(0)
#define FD_CB_EVENT_STOPPED	  BIT(1)
#define FD_CB_EVENT_STREAM	  BIT(2)
#define FD_CB_EVENT_RESULT	  BIT(3)
#define FD_CB_EVENT_COMPARE_SCORE BIT(4)

typedef void (*fd_gcl_event_cb_t)(uint32_t event, void *data, size_t len, void *priv);

int fd_gcl_init(void);

int fd_gcl_deinit(void);

int fd_gcl_prepare(void);

int fd_gcl_reset(void);

int fd_gcl_engine_start(void);

int fd_gcl_engine_stop(void);

int fd_gcl_params_set(const fd_gcl_params_t *params);

int fd_gcl_params_get(fd_gcl_params_t *params);

int fd_gcl_stream_write(uint8_t *data, size_t len);

int fd_gcl_compare(const fd_gcl_feature_t *features, uint32_t features_cnt);

int fd_gcl_add_callback(uint32_t events, fd_gcl_event_cb_t cb, void *priv);

int fd_gcl_remove_callback(fd_gcl_event_cb_t cb);
