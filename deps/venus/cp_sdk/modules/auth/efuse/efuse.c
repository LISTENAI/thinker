
#include "venus_cp.h"
#include "efuse.h"

typedef enum{
    efuse_type_device_type = 1,
    efuse_type_uuid_low = 2,
    efuse_type_uuid_high = 3,
} efuse_type_e;

static EFUSE_RegDef *efuse = ((EFUSE_RegDef *) AON_EFUSECTRL_BASE);
static ANA_RegDef *ana_aon_regs = (ANA_RegDef *)AON_AON_BASE;
static AON_RegDef *aon_pmuctrl_regs = (AON_RegDef *)AON_PMUCTRL_BASE;

static int efuse_init(void)
{
//  enable ldo25
	ana_aon_regs->REG_0X038.bit.LDO25_EN = 1;

//  select pclk for efuse
	aon_pmuctrl_regs->REG_AON_CRM_CTRL1.bit.SEL_EFUSE_CLK = 1;
	aon_pmuctrl_regs->REG_AON_CRM_CTRL1.bit.ENA_EFUSE_CLK = 1;

	return 0;
}

static int8_t efuse_read_word(efuse_type_e addr, uint32_t *val)
{
	int8_t ret = -1;

	if(addr < 0x10) {
		efuse->REG_CMD_CTL.bit.EFU_CMD_ADDR = addr;
		efuse->REG_CMD_CTL.bit.EFU_CMD_TYPE = 0;  //read mode
		efuse->REG_CMD_CTL.bit.EFU_CMD_START = 1;
		while(efuse->REG_CMD_CTL.bit.EFU_CMD_START);
		*val = efuse->REG_RD_DATA.all;
		ret = 0;
	}
	return ret;
}

void efuse_get_hwinfo(hwinfo_t *hwinfo)
{
    uint32_t val;
    efuse_init();

    efuse_read_word(efuse_type_device_type, &val);
    hwinfo->device_type = val >> 12;

    efuse_read_word(efuse_type_uuid_low, &val);
    hwinfo->device_uuid = val;

    efuse_read_word(efuse_type_uuid_high, &val);
    hwinfo->device_uuid += (uint64_t)val << 32;
}

void efuse_get_device_type(uint32_t *device_type)
{
    uint32_t val;
    efuse_init();

    efuse_read_word(efuse_type_device_type, &val);
    *device_type = val >> 12;
}

void efuse_get_device_uuid(uint64_t *device_uuid)
{
    uint32_t val[2];
    efuse_init();

    efuse_read_word(efuse_type_uuid_low, &val[0]);

    efuse_read_word(efuse_type_uuid_high, &val[1]);
    *device_uuid = val[0] + ((uint64_t)val[1] << 32);
}
