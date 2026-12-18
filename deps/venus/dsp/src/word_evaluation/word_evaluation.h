#ifndef __WORD_EVALUATION_H__
#define __WORD_EVALUATION_H__

#include <stddef.h>
#include <stdint.h>

typedef struct
{
	char *mlp_encoder_addr;
	uint32_t mlp_encoder_size;
	char *mlp_decoder_addr;
	uint32_t mlp_decoder_size;
	char *phone_dict_addr;
	uint32_t phone_dict_size;

} word_evaluation_res_info;

typedef struct
{
	char *share_mem_addr;
	uint32_t share_mem_size;
	char *inst_mem_addr;
	uint32_t inst_mem_size;
} word_evaluation_execute_info;




int word_evaluation_init(const word_evaluation_res_info *res_info, const word_evaluation_execute_info *exec_info);


#endif // __WORD_EVALUATION_H__
