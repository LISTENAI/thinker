set PYTHON="D:/env/tools/Python/Python313/python.exe"
set OCTAVE_PATH="D:/env/mars/GNU Octave/Octave-6.2.0/mingw32/bin/octave-cli.exe"

@echo off
setlocal enabledelayedexpansion

if not exist "./asm/" (
    mkdir "./asm/"
)

del /Q "./asm/*.s"
del /Q "./asm/*.h"
del /Q "./asm/*.c"

%OCTAVE_PATH% --eval "run('./main.m')"

::vector
%PYTHON% ../luna_asm.py -i ./asm/luna_api_vector_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/luna_api_vector_cmp.s
%PYTHON% ../luna_asm.py -i ./asm/luna_api_vector_maxmin.s
%PYTHON% ../luna_asm.py -i ./asm/luna_api_vector_conj.s
%PYTHON% ../luna_asm.py -i ./asm/luna_api_vector_sum.s
%PYTHON% ../luna_asm.py -i ./asm/luna_api_vector_div.s
%PYTHON% ../luna_asm.py -i ./asm/luna_api_vector_sqrt.s
%PYTHON% ../luna_asm.py -i ./asm/luna_api_vec_cplx_mul.s
%PYTHON% ../luna_asm.py -i ./asm/luna_api_vec_cplx_modulus.s

::misc
%PYTHON% ../luna_asm.py -i ./asm/memset_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/memcpy_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/activate_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/vector_exp_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/memcpy_ahb_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/lut_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/lut_act_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/luna_gpdma_start_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/luna_gpdma_wait_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/luna_crc32.s
%PYTHON% ../luna_asm.py -i ./asm/luna_rgb_sub128_cmd.s

::matrix
%PYTHON% ../luna_asm.py -i ./asm/matrix_mul_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/matrix_transpose_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/luna_matrix_transpose_3d_wch_cmd.s
::fft
%PYTHON% ../luna_asm.py -i ./asm/fft_cmd.s
::conv 
%PYTHON% ../luna_asm.py -i ./asm/luna_api_split_cnn.s
%PYTHON% ../luna_asm.py -i ./asm/luna_api_split_depthwise.s
%PYTHON% ../luna_asm.py -i ./asm/luna_api_split_pool.s
%PYTHON% ../luna_asm.py -i ./asm/luna_api_split_deconv.s

:: merge commands
python ./merge.py ./asm/matrix_mul_cmd.s.c ./asm/matrix_transpose_cmd.s.c ./asm/luna_matrix_transpose_3d_wch_cmd.s.c -o ../../../../../modules/luna/cmd/luna_matrix_cmd.c
python ./merge.py ./asm/memset_cmd.s.c ./asm/memcpy_cmd.s.c ./asm/activate_cmd.s.c ./asm/vector_exp_cmd.s.c ./asm/memcpy_ahb_cmd.s.c ./asm/lut_cmd.s.c ./asm/lut_act_cmd.s.c  ./asm/luna_gpdma_start_cmd.s.c ./asm/luna_gpdma_wait_cmd.s.c ./asm/luna_crc32.s.c ./asm/luna_rgb_sub128_cmd.s.c -o ../../../../../modules/luna/cmd/luna_misc_cmd.c
python ./merge.py ./asm/fft_cmd.s.c -o ../../../../../modules/luna/cmd/luna_fft_cmd.c
python ./merge.py ./asm/luna_api_split_cnn.s.c ./asm/luna_api_split_depthwise.s.c ./asm/luna_api_split_pool.s.c ./asm/luna_api_split_deconv.s.c -o ../../../../../modules/luna/cmd/luna_cnn_cmd.c

python ./merge.py ^
./asm/luna_api_vector_cmd.s.c ^
./asm/luna_api_vector_cmp.s.c ^
./asm/luna_api_vector_maxmin.s.c  ^
./asm/luna_api_vector_conj.s.c  ^
./asm/luna_api_vector_sum.s.c  ^
./asm/luna_api_vector_div.s.c  ^
./asm/luna_api_vector_sqrt.s.c  ^
./asm/luna_api_vec_cplx_mul.s.c  ^
./asm/luna_api_vec_cplx_modulus.s.c  ^
-o ../../../../../modules/luna/cmd/luna_vector_cmd.c