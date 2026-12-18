set PYTHON="D:\env\tools\Python\Python313\python.exe"
set OCTAVE_PATH="D:\env\mars\GNU Octave\Octave-6.2.0\mingw32\bin\octave-cli.exe"

mkdir ./asm/

%OCTAVE_PATH% --eval "run('./sigmoid_q_test.m')"
%OCTAVE_PATH% --eval "run('./tanh_q_test.m')"
%OCTAVE_PATH% --eval "run('./swish_q_test.m')"
%OCTAVE_PATH% --eval "run('./gelu_q_test.m')"
