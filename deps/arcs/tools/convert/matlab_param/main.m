matrix_transpose_ex_param('./asm/matrix_transpose_cmd.s', 'luna_matrix_transpose_cmd', 8);
matrix_param('./asm/matrix_mul_cmd.s', 'luna_matrix_mul_cmd', 8, 8);
matrix_transpose_3d_wch_param('./asm/matrix_transpose_3d_wch_cmd.s', 'luna_matrix_transpose_3d_wch_cmd', 8, 0x012);

activate_relux_param("./asm/activate_relux_cmd.s", "luna_api_activate_relux_cmd");
activate_relux_param("./asm/activate_relux_cmd.s", "luna_api_activate_relux_cmd");
softmax_v1_ex_param('./asm/softmax_cmd.s', 'luna_api_softmax_cmd');
lut_param("./asm/lut_cmd.s", "luna_api_lut_cmd");

memcpy_psram2share_new_param("./asm/psrammemcpy_new_cmd.s", "luna_api_psrammemcpy_new_cmd");