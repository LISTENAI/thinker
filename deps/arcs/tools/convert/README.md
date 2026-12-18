## CONVERT

matlab转asm脚本

## 步骤

* 安装(matlab2python)

git clone https://github.com/ebranlard/matlab2python

* 执行转换脚本(run.bat)

```
::python matlab2python.py ./matlab/memcpy_param.m -o ./mat2python/memcpy.py
python ./mat2python/memcpy.py 
python luna_asm.py -i ./asm/memcpy.s -f h
python luna_asm.py -i ./asm/memcpy.s -f c
```