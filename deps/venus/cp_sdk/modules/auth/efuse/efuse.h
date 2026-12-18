#ifndef __EFUSE_H__
#define __EFUSE_H__

#include <stdint.h>

typedef struct {
	uint64_t device_uuid;
	uint32_t device_type;
}hwinfo_t;

void efuse_get_hwinfo(hwinfo_t *hwinfo);
void efuse_get_device_type(uint32_t *device_type);
void efuse_get_device_uuid(uint64_t *device_uuid);


#endif
