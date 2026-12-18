
#include "word_evaluation.h"
#include "venus_log.h"
#include "ls_csp.h"

static LS_CSP_HANDLE h_csp_inst = NULL;

static void init_res(T_csp_res *res, const word_evaluation_res_info *res_info)
{
	res->res_buf_arr_[CSP_INDEX_MLP_ENCODER]        = (char*)res_info->mlp_encoder_addr;
	res->res_size_arr_[CSP_INDEX_MLP_ENCODER]       = res_info->mlp_encoder_size;
	res->res_buf_arr_[CSP_INDEX_MLP_DECODER]        = (char*)res_info->mlp_decoder_addr;
	res->res_size_arr_[CSP_INDEX_MLP_DECODER]       = res_info->mlp_decoder_size;
	res->res_buf_arr_[CSP_INDEX_PHONE_DICT] 		  = (char*)res_info->phone_dict_addr;
	res->res_size_arr_[CSP_INDEX_PHONE_DICT] 		  = res_info->phone_dict_size;

}

static void init_exec_info(T_csp_init_param *params, const word_evaluation_execute_info *exec_info)
{
	params->inst_mem_addr = exec_info->inst_mem_addr;
	params->inst_mem_size = exec_info->inst_mem_size;
	params->share_mem_addr = exec_info->share_mem_addr;
	params->share_mem_size = exec_info->share_mem_size;
}

struct comp_device csp_dev{

};
struct comp_device* csp_create(void)
{

	T_csp_res csp_res = { 0 };
	T_csp_init_param t_csp_init_param;
	int ret = 0;
	if (res_info == NULL || exec_info == NULL) {
		return -1;
	}

	init_res(&csp_res, res_info);
	init_exec_info(&t_csp_init_param, exec_info);
	t_csp_init_param.res = csp_res;

	ret = ls_csp_create(&h_csp_inst, &t_csp_init_param);
	

	return ret;
}

	struct comp_device *(*create)(void);
    int *(*destroy)(struct comp_device* dev);
    int *(*load_res)(struct comp_device* dev,comp_res_info_t* res);
    int *(*params)(struct comp_device* dev,void* params);
    int *(*write)(struct comp_device* dev,uint8_t* data,uint32_t len);
    int *(*read)(struct comp_device* dev,uint8_t* buffer,size_t size);
    int *(*control)(struct comp_device* dev,void* data,uint32_t len);
    int *(*register_cb)(struct comp_device* dev,int event,comp_callbacks_t cb,void* priv); 
int csp_destroy(struct comp_device* dev){

}
int word_evaluation_deinit(void)
{

	return 0;
}

int word_evaluation_write(char* pcm,uint32_t len)
{

	return 0;
}

int word_evaluation_get_rlt(char* buffer,size_t size)
{

	return 0;
}


int word_evaluation_abort(void)
{

	return 0;
}



