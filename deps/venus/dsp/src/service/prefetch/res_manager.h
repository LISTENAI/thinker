#include "stdint.h"
#include <string.h>
#include <stdio.h>

#define RES_ALIGN_SIZE  512
#define RES_UPPER_ALIGN(size)   (((size) + RES_ALIGN_SIZE - 1) & (~(RES_ALIGN_SIZE - 1)))

#define OCR_RES_LEN         (4301808)
#define XTTS_RES_LEN        (3567504)
#define TRANS_RES_LEN       (4725568)
#define WSP_ENCODER_LEN		(3592784)
#define WSP_DECODER_LEN		(419904)
#define FETCH_BUF_SIZE		(RES_UPPER_ALIGN(CONFIG_PREFETCH_BUFFER_SIZE) + RES_ALIGN_SIZE)

#define OCR_RES_INDEX		(1)
#define XTTS_PARTA_INDEX	(2) 
#define XTTS_PARTB_INDEX	(3) 
#define TRANS_PARTA_INDEX	(4) 
#define TRANS_PARTB_INDEX	(5) 

typedef enum {
	RES_NONE = 0x00,
	OCR_TOTAL = 0x03,
	XTTS_PARTA = 0x04,
	XTTS_PARTB = 0x08,
	XTTS_TOTAL = 0x0c,
	TRANS_PARTA = 0x10,
	TRANS_PARTB = 0x20,
	TRANS_TOTAL = 0x30,
	WSP_TOTAL = 0xc0,
} res_type_e;

typedef enum {
	RES_UNFETCH,
	RES_FETCHING,
	RES_FETCHED
} res_status_e;

typedef enum {
	XTTS_PREPOSITION_MODE,
	XTTS_POSTPOSITION_MODE,
} res_fetch_mode_e;

typedef struct {
	uint32_t buf_base;
	uint32_t buf_len;
} res_manager_config_t;

typedef struct {
	//基于共享空间的偏移量
	uint32_t offset;

	//内存块的大小
	uint32_t size;

	//资源块存储在flash中的地址
	uint32_t flash_addr;
} chunk_uint_t;

typedef struct {
	//数据类型
	res_type_e type;

	chunk_uint_t chunk_uint;
} chunk_t;

typedef struct {
	res_type_e type;
	uint32_t ram_addr;
	uint32_t size;
} res_fetch_info_t;

int res_manager_init(res_manager_config_t *cfg);

/**
 * @brief  预加载模式设置
 * @param  mode: 模式
 * @return 0-成功   -1-失败
 */
int res_manager_mode_set(res_fetch_mode_e mode);

/**
 * @brief  加载资源
 * 		   1.资源已加载则直接返回资源缓存信息
 *         2.资源正在加载则等待资源加载完毕，并返回资源缓存信息
 *         3.资源未加载，则强制加载资源，无论共享空间是否存在其他资源
 * @param  res：资源类型
 * @param  info[out]: 资源加载信息
 * @return 0-可加载   -1-加载失败
 */
int res_manager_fetch(res_type_e res, res_fetch_info_t *info);

/**
 * @brief  预加载资源
 * @param  res：资源类型
 * @return 0-可加载   -1-无空闲空间  -2-该资源已加载
 */
int res_manager_prefetch(res_type_e res);

/**
 * @brief  释放已加载的资源
 * @param  res：资源类型
 * @return 0-释放成功   -1-释放失败（该资源未加载）
 */
int res_manager_release(res_type_e res);

/**
 * @brief  释放所有已加载的资源
 * @param  res：资源类型
 * @return 0-释放成功   -1-释放失败（该资源未加载）
 */
int res_manager_release_all(void);
