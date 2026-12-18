
%vector
vector_operator_v6("./asm/luna_api_vector_cmd.s", "luna_api_vector_cmd");
vector_cmp_v5("./asm/luna_api_vector_cmp.s", "luna_api_vector_cmp");
vector_maxmin_v4("./asm/luna_api_vector_maxmin.s", "luna_api_vector_maxmin");
vector_conj_v7("./asm/luna_api_vector_conj.s", "luna_api_vector_conj");
vector_sum_v3("./asm/luna_api_vector_sum.s", "luna_api_vector_sum");
vector_div_v1("./asm/luna_api_vector_div.s", "luna_api_vector_div");
vector_sqrt_v2("./asm/luna_api_vector_sqrt.s", "luna_api_vector_sqrt");
vector_cplx_v1("./asm/luna_api_vec_cplx_mul.s", "luna_api_vec_cplx_mul");
vector_cplx_intv_v0("./asm/luna_api_vec_cplx_modulus.s", "luna_api_vec_cplx_modulus");

%misc
memset_param("./asm/memset_cmd.s", "luna_api_memset");
memcpy_param("./asm/memcpy_cmd.s", "luna_api_memcpy");
activate_param("./asm/activate_cmd.s", "luna_api_activate");
vector_exp_param("./asm/vector_exp_cmd.s", "luna_api_exp");
memcpy_ahb_param("./asm/memcpy_ahb_cmd.s", "luna_api_psrammemcpy");
lut_param("./asm/lut_cmd.s", "luna_api_lut_new");
lut_act_param("./asm/lut_act_cmd.s", "luna_api_lut_act");
gpdma2d_param_start("./asm/luna_gpdma_start_cmd.s", "luna_api_gpdma_start");
%gpdma2d_param_wait("./asm/luna_gpdma_wait_cmd.s", "luna_api_gpdma_wait");
rgb_sub128_param("./asm/luna_rgb_sub128_cmd.s", "luna_api_rgb_sub128")

%activate_v4("./asm/activate_v4.s", "activate_v4_cmd")
memset_noblocking_param("./asm/memset_noblocking_cmd.s", "memset_noblocking_cmd");
%matrix
matrix_param("./asm/matrix_mul_cmd.s", "luna_matrix_mul_cmd");
matrix_transpose_param("./asm/matrix_transpose_cmd.s", "luna_matrix_transpose_cmd");
matrix_copy_param("./asm/luna_matrix_transpose_3d_wch_cmd.s", "luna_matrix_transpose_3d_wch_cmd");



%fft
fft_v1("./asm/fft_v1.s", "fft_v1_cmd");
fft_param("./asm/fft_cmd.s", "luna_fft_cmd");

%conv
dilation_split_v0_param("./asm/luna_api_split_cnn.s", "luna_api_split_cnn");
dw_split_v0_param("./asm/luna_api_split_depthwise.s", "luna_api_split_depthwise");
pool_split_v0_param("./asm/luna_api_split_pool.s", "luna_api_split_pool");
deconv_split_v0_param("./asm/luna_api_split_deconv.s", "luna_api_split_deconv");