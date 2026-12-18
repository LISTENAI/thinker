#pragma once

#define MAX_FEATURE_DIMS  (384)
#define MAX_ALIGIN_POINTS (68)
#define MAX_DETECT_FACES  (5)

typedef struct {
	int x;
	int y;
	int w;
	int h;
} cv_rect_t;

typedef struct {
	float x;
	float y;
} cv_point_t;

typedef struct {
	cv_rect_t detect_rect;
	float detect_score;
	float detect_iou_score;
	float anti_spoofing_score;
	int anti_spoofing_status;
	cv_point_t align_points[MAX_ALIGIN_POINTS];
	float align_visble[MAX_ALIGIN_POINTS];
	float align_confidence[MAX_ALIGIN_POINTS];
	int align_points_size;
	float head_yaw;
	float head_pitch;
	float head_roll;
	int head_pose_status;
	float right_eye_visble;
	float left_eye_visble;
	float mouth_visble;
	float avg_confidence;
	int visble_status;
	int avg_confidence_status;
	float feature[MAX_FEATURE_DIMS];
	int feature_dim;
} ifr_face_recog_result_t;
