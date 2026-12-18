set PYTHON="D:\env\tools\Python\Python313\python.exe"
set OCTAVE_PATH="D:\env\mars\GNU Octave\Octave-6.2.0\mingw32\bin\octave-cli.exe"

::%OCTAVE_PATH% --eval "run('./memcpy_ahb.m')"
::%OCTAVE_PATH% --eval "run('./lut.m')"
::%OCTAVE_PATH% --eval "run('./memset.m')"
::%OCTAVE_PATH% --eval "run('./lut_act_v4.m')"

::%OCTAVE_PATH% --eval "run('./matrix_v4.m')"
::%OCTAVE_PATH% --eval "run('./matrix_transpose_v1.m')"
%OCTAVE_PATH% --eval "run('./concat_v2.m')"
::%OCTAVE_PATH% --eval "run('./vector_exp_v2.m')"
::%OCTAVE_PATH% --eval "run('./vector_exp_v3.m')"


%PYTHON% ../luna_asm.py -i ./test.s