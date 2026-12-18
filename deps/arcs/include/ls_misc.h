
#ifndef _LS_TEMP_H_
#define _LS_TEMP_H_


void ls_read_efuse_temp_para(void);

int32_t ls_get_cur_temp(void);

void ls_temp_por_update(void);

int8_t ls_efuse_read_word(uint8_t addr, uint32_t *val);
int ls_efuse_write_word(uint32_t addr, uint32_t val);


/// @}

#endif
