
#include <string.h>
#include <stdbool.h>

#include "efuse.h"
#include "venus_log.h"

#include "mbedtls/pk.h"
#include "mbedtls/rsa.h"
#include "mbedtls/sha256.h"
#include "mbedtls/base64.h"
#include "mbedtls/memory_buffer_alloc.h"

#include "config_cp.h"

#define printk

#define CAPACITY_ALL		"LS_DEV;"	// 全部功能
#define CAPACITY_BOARD		"LS_BOARD;"	// 评估板功能
#define CAPACITY_BOARD_STR	"OCR3;OCR4;XTTS100;XTTS110;TRANS;WSP;CSP_W;CSP_S;DETECT_SIT;SDK_ASR;"

#define AUTH_CHECK(cond, ret, fmt, ...)													\
		do{ 																			\
			if(!(cond)){																\
				CLOGE("%s:%d Check failed"fmt, __FUNCTION__, __LINE__, ##__VA_ARGS__);	\
				return (ret);															\
			}																			\
		}while(0)

#define MBEDTLS_HEAP_SIZE (8192)
static unsigned char _mbedtls_heap[MBEDTLS_HEAP_SIZE];
static unsigned char binary_data[512];

static const char *PUBLIC_KEY = \
	"-----BEGIN PUBLIC KEY-----\n" \
	"MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAsCVYvuTyxi8BwoUZdrCl" \
	"I+oP7oF+przjBje4a4055KUe1u0VP+A6XgkcCUaAHG8WoOozJEn/Z67yaOhQT4GD" \
	"uXrLM+I4+iWCPsVg7sHM9/Ny8YA/1oFyftB6bb7uAxZPH5Fz7UxjGP1sIedo07Uu" \
	"uXljHxBWnyUiVLiSQpYfjlCsR2sQDHEuRo8gxAENnQtmt8S0GkEj+fHwdOypoUuN" \
	"QwCYAYFS9Ztgj+QV42TzzWlxDV9vyqjfK8KnetSw/nCVI7sTVyc4ApPhJHmlxe4m" \
	"zFwwknLaOt6Gq6RUspWkoBOOHyUnXYfzT1vm6zl89ENaa24+eD1uzx/6WvH6Pq0Q" \
	"qwIDAQAB\n" \
	"-----END PUBLIC KEY-----\n";

#define AUTH_LEN (4096)
#define CSK6011_FLASH_START_ADDR (0x68000000)

typedef struct{
	char raw_string[256];
	char signed_string[512];
}auth_info_t;

static uint8_t flash_data[AUTH_LEN + 10];
static auth_info_t auth_info;

static void mbedtls_init(void)
{
	mbedtls_memory_buffer_alloc_init(_mbedtls_heap, sizeof(_mbedtls_heap));
}

static int rsa_verify(const char *raw, const char *signature)
{
	mbedtls_init();

	int ret = 0;
	int decoded_len = 0;
	mbedtls_pk_context pk;
	unsigned char hash[32];
	
	memset(hash, 0, sizeof(hash));
	memset((void *)&binary_data[0], 0, sizeof(binary_data));

	mbedtls_pk_init(&pk);

	/* Attention: must include '\0' */
	ret = mbedtls_pk_parse_public_key(&pk, (const unsigned char *)PUBLIC_KEY, strlen((const char *)PUBLIC_KEY) + 1);
	AUTH_CHECK(ret == 0, -1, "mbedtls_pk_parse_public_key: %d", ret);

	ret = mbedtls_rsa_set_padding(mbedtls_pk_rsa(pk), MBEDTLS_RSA_PKCS_V15, MBEDTLS_MD_SHA256);
	AUTH_CHECK(ret == 0, -1, "mbedtls_rsa_set_padding: %d", ret);

	/* Attention: don't use sizeof()， because calculate sha256 not include '\0' */
	ret = mbedtls_sha256((const unsigned char *)raw, strlen(raw), hash, 0);
	AUTH_CHECK(ret == 0, -1, "mbedtls_sha256: %d", ret);

	ret = mbedtls_base64_decode(NULL, 0, (size_t *)&decoded_len, (const unsigned char *)signature, strlen(signature));
	if(ret != 0 && ret != MBEDTLS_ERR_BASE64_BUFFER_TOO_SMALL){
		printk("Get signature bin size len : %d", decoded_len);
		printk("mbedtls_base64_decode failed: %d, decoded_len: %d\n", ret, decoded_len);
	}

	ret = mbedtls_base64_decode(&binary_data[0], decoded_len, (size_t *)&decoded_len, (const unsigned char *)signature, strlen(signature));
	AUTH_CHECK(ret == 0, -1, "mbedtls_base64_decode: %d", ret);

	ret = mbedtls_pk_verify(&pk, MBEDTLS_MD_SHA256, hash, 0, &binary_data[0], decoded_len);
	AUTH_CHECK(ret == 0, -1, "mbedtls_pk_verify: %d", ret);

	mbedtls_pk_free(&pk);

	return ret;
}


static char up_char(char ch)
{
	if(ch >= 'a' && ch <= 'z'){
		return ch - 32;
	}else{
		return ch;
	}
}


int auth_init(void){
	
	int ret = 0;
	hwinfo_t hwinfo;

	memset(&auth_info, 0, sizeof(auth_info_t));

	// copy flash data
	printk("flash size: 0x%x", CONFIG_FLASH_SIZE);
	memset(flash_data, 0, sizeof(flash_data));
	
	uint8_t *flash_addr = (uint8_t *)(CSK6011_FLASH_START_ADDR + CONFIG_FLASH_SIZE - AUTH_LEN);
	memcpy(flash_data, flash_addr, AUTH_LEN);

	// get device uuid
	efuse_get_hwinfo(&hwinfo);
	printk("DEVICE_UUID: 0x%llx, DEVICE_TYPE: 0x%x", hwinfo.device_uuid, hwinfo.device_type);

	char device_id[20];
	memset(device_id, 0, sizeof(device_id));
	int cnt = 0;
	for(int i = 0; i < 8; i++){
		ret = snprintf(&device_id[cnt], 20 - ret, "%02X", *((uint8_t *)&hwinfo.device_uuid + i));
		cnt += ret;
	}
	printk("device_id[little endian]: %s\n", device_id);

	// get feature list string
	char *p1 = strstr((const char *)&flash_data[0], ">>");
	AUTH_CHECK(p1 != NULL, -1, "can't find >>");
	int len = p1 - (char *)(&flash_data[0]);
	AUTH_CHECK(len > 0, -1, "feature list len: %d", len);

	// get raw string
	int raw_len = 0;
	memset(auth_info.raw_string, 0, sizeof(auth_info.raw_string));
	memcpy(&auth_info.raw_string[raw_len], device_id, strlen(device_id));
	raw_len += strlen(device_id);
	memcpy(&auth_info.raw_string[raw_len], ">>", strlen(">>"));
	raw_len += strlen(">>");
	memcpy(&auth_info.raw_string[raw_len], &flash_data[0], len);
	raw_len += len;
	auth_info.raw_string[raw_len] = '\0';
	printk("raw string: %s", auth_info.raw_string);

	// get signed string
	char *p2 = strstr((const char *)(p1 + 2), "\r\n");
	if(p2 == NULL){
		memset(auth_info.raw_string,0,sizeof(auth_info.raw_string));
	}
	AUTH_CHECK(p2 != NULL, -1, "can't find \r\n");

	len = p2 - p1 -2;
	if(len == 0){
		memset(auth_info.raw_string,0,sizeof(auth_info.raw_string));
	}
	AUTH_CHECK(len > 0, -1, "signed len: %d", len);
	memset(auth_info.signed_string, 0, sizeof(auth_info.signed_string));
	memcpy(auth_info.signed_string, p1 + 2, len);
	auth_info.signed_string[len] = '\0';
	printk("signed string:%s", auth_info.signed_string);

	// rsa verify
	ret = rsa_verify(auth_info.raw_string, auth_info.signed_string);
	if(ret != 0){
		memset(auth_info.raw_string,0,sizeof(auth_info.raw_string));
	}
	AUTH_CHECK(ret == 0, -1, "rsa verify failed: %d", ret);
	return 0;

}

bool auth_check(char *raw)
{
	char* p1;

	// check capacity is enabled ?
	p1 = strstr(auth_info.raw_string, raw);
	if(p1 != NULL){
		return true;
	}

	p1 = strstr(auth_info.raw_string, CAPACITY_ALL);
	if(p1 != NULL){
		return true;
	}

	p1 = strstr(auth_info.raw_string, CAPACITY_BOARD);
	AUTH_CHECK(p1 != NULL, 0, "auth string: %s not match %s, %s, %s", auth_info.raw_string, raw, CAPACITY_ALL, CAPACITY_BOARD);

	p1 = strstr(CAPACITY_BOARD_STR, raw);
	AUTH_CHECK(p1 != NULL, 0, "auth string: %s match %s, but request string: %s not in %s", auth_info.raw_string, CAPACITY_BOARD, raw, CAPACITY_BOARD_STR);
	return true;
}
