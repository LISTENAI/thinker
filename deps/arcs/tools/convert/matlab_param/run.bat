set PYTHON="D:/Program Files/Python/Python38/python.exe"
mkdir ./asm/
%PYTHON% ../luna_asm.py -i ./asm/matrix_mul_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/matrix_transpose_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/matrix_transpose_3d_wch_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/activate_relux_cmd.s

%PYTHON% ../luna_asm.py -i ./asm/softmax_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/lut_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/memcpy_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/psrammemcpy_cmd.s
%PYTHON% ../luna_asm.py -i ./asm/psrammemcpy_new_cmd.s
::cat ./asm/matrix*.c > ./asm/matrix.h
::cat ./asm/*fft*.c > ./asm/fft.h

::%PYTHON% ../luna_asm.py -i ../matlab/test.s