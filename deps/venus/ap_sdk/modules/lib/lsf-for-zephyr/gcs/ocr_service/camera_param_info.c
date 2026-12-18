/*
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/kernel.h>
#include <zephyr/device.h>
#include <zephyr/drivers/flash.h>
#include <zephyr/storage/flash_map.h>
#include "camera_param_info.h"
#include "errno_gcp.h"
#include "cJSON.h"
#include "gcl_heap.h"

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(camera_param, CONFIG_LOG_DEFAULT_LEVEL);

#define STORAGE_FLASH_AREA_ID FIXED_PARTITION_ID(camera_param_storage)
#define STORAGE_BLOCK_SIZE (4096)

#define MAGIC_OFFSET 0
#define PARAM_INFO_OFFSET 4

#define CAMERA_PARAM_INFO_MAGIC 0x5a5aa5a5


static void _camera_param_set_default(camera_hardinfo_t *camera_param)
{
    camera_param->x_shift = CONFIG_CAM_DEFAULT_X_SHIFT;
    camera_param->y_shift = CONFIG_CAM_DEFAULT_Y_SHIFT;
    camera_param->height = CONFIG_CAM_DEFAULT_HEIGHT;
    camera_param->width = CONFIG_CAM_DEFAULT_WIDTH;
    camera_param->handmode = CONFIG_CAM_DEFAULT_HANDMODE;
    camera_param->brightness = CONFIG_CAM_BRIGHTNESS;    
	camera_param->version = CONFIG_CAM_COOR_VERSION;
}

int camera_save_param_info(camera_hardinfo_t *camera_param)
{
	int ret = 0;
	const struct flash_area *fa;
	uint32_t magic = CAMERA_PARAM_INFO_MAGIC;

	ret = flash_area_open(STORAGE_FLASH_AREA_ID, &fa);
	if(ret){
		LOG_ERR("flash partiton open failed!,ret[%d]", ret);
		return ret;
	}


	ret = flash_area_erase(fa, 0, STORAGE_BLOCK_SIZE);
	if (ret) {
		LOG_ERR("flash partiton erase failed!,ret[%d]", ret);
        flash_area_close(fa);
		return ret;
	}

	cJSON *json_root = cJSON_CreateObject();  // create a json array root
	cJSON_AddNumberToObject(json_root, "x_shift", camera_param->x_shift);
	cJSON_AddNumberToObject(json_root, "y_shift", camera_param->y_shift);
	cJSON_AddNumberToObject(json_root, "height", camera_param->height);
	cJSON_AddNumberToObject(json_root, "width", camera_param->width);
	cJSON_AddNumberToObject(json_root, "handmode", camera_param->handmode);
	cJSON_AddNumberToObject(json_root, "version", camera_param->version);
	cJSON_AddNumberToObject(json_root, "brightness", camera_param->brightness);

	char *_adjsut_info_json = cJSON_Print(json_root);

	
    ret = flash_area_write(fa, MAGIC_OFFSET, (uint8_t *)&magic, sizeof(uint32_t));
	ret |= flash_area_write(fa, PARAM_INFO_OFFSET, (uint8_t *)_adjsut_info_json, strlen(_adjsut_info_json));
	if(ret){
		LOG_ERR("flash partiton write failed!,ret[%d]", ret);
		goto _end;

	}

	LOG_INF("camera save param:\r\n %s", _adjsut_info_json);

_end:
	cJSON_free(_adjsut_info_json);
	cJSON_Delete(json_root);
	flash_area_close(fa);

	return 0;
}

int camera_get_param_info(camera_hardinfo_t *camera_param)
{
	int ret = 0;
	const struct flash_area *fa;
    uint32_t magic = 0;
	cJSON *root = NULL;
	char *str = NULL;

	ret = flash_area_open(STORAGE_FLASH_AREA_ID, &fa);
	if(ret){
		LOG_ERR("flash partiton open failed!,ret[%d]", ret);
		return ret;
	}

    ret = flash_area_read(fa, MAGIC_OFFSET, (uint8_t *)&magic, sizeof(uint32_t));
	if(ret){
		LOG_ERR("read camera magic failed!,ret[%d]", ret);
	}

    if(magic != CAMERA_PARAM_INFO_MAGIC){
        LOG_WRN("camera param info magic error!");
        _camera_param_set_default(camera_param);
		flash_area_close(fa);
        return -1;
    }

	uint8_t *_info = gcl_heap_malloc(STORAGE_BLOCK_SIZE);
	if(!_info){
		LOG_ERR("ocr param info malloc failed!");
		flash_area_close(fa);
		return -GCL_ERR_NO_MEM;
	}

	ret = flash_area_read(fa, PARAM_INFO_OFFSET, _info, STORAGE_BLOCK_SIZE - PARAM_INFO_OFFSET);
	if(ret){
		LOG_ERR("read camera param failed!,ret[%d]", ret);
		if(_info){
			gcl_heap_free(_info);
		} 
		flash_area_close(fa);
		return ret;
	}

	flash_area_close(fa);

	root = cJSON_Parse(_info);
	if (!root) {
		LOG_ERR("parse adjust info failed \n");
		if(_info){
			gcl_heap_free(_info);
		} 
		return -GCL_ERR_INVALID_ARG;
	}

	str = cJSON_Print(root);
	LOG_INF("get camera param info: \r\n %s", str);

	cJSON *sub_root = cJSON_GetObjectItem(root, "x_shift");
	if (sub_root) {
		camera_param->x_shift = sub_root->valueint;
	}else{
		camera_param->x_shift = CONFIG_CAM_DEFAULT_X_SHIFT;
	}
		
	sub_root = cJSON_GetObjectItem(root, "y_shift");
	if (sub_root) {
		camera_param->y_shift = sub_root->valueint;
	}else{
		camera_param->y_shift = CONFIG_CAM_DEFAULT_Y_SHIFT;
	}

	sub_root = cJSON_GetObjectItem(root, "height");
	if (sub_root) {
		camera_param->height = sub_root->valueint;
	}else{
		camera_param->height = CONFIG_CAM_DEFAULT_HEIGHT;
	}

	sub_root = cJSON_GetObjectItem(root, "width");
	if (sub_root) {
		camera_param->width = sub_root->valueint;
	}else{
		camera_param->width = CONFIG_CAM_DEFAULT_WIDTH;
	}

	sub_root = cJSON_GetObjectItem(root, "handmode");
	if (sub_root) {
		camera_param->handmode = sub_root->valueint;
	}else{
		camera_param->handmode = CONFIG_CAM_DEFAULT_HANDMODE;
	}

	sub_root = cJSON_GetObjectItem(root, "brightness");
	if (sub_root) {
		camera_param->brightness = sub_root->valueint;
	}else{
		camera_param->brightness = CONFIG_CAM_BRIGHTNESS;
	}

	sub_root = cJSON_GetObjectItem(root, "version");
	if (sub_root) {
		camera_param->version = sub_root->valueint;
	}else{
		camera_param->version = CONFIG_CAM_COOR_VERSION;
	}
		
	if(root){
		cJSON_Delete(root);
	}

	if(str){
		cJSON_free(str);
	}

	if(_info){
		gcl_heap_free(_info);
	} 

	return 0;
}
