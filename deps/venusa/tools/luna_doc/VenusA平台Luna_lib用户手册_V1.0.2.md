<center><strong><font size="6">目录</font></strong></center>

[toc]


---
# 版本历史
---
<table>
    <tr>
        <th style="text-align:center; font-weight:bold;">时间</th>
        <th style="text-align:center; font-weight:bold;">版本</th>
        <th style="text-align:center; font-weight:bold;">描述</th>
        <th style="text-align:center; font-weight:bold;">作者</th>
    </tr>
    <tr>
        <td>2025-11-10</td>
        <td><1.0.0></td>
        <td>初始版本</td>
        <td>张洋洋</td>
    </tr>
    <tr>
        <td>2026-01-19</td>
        <td><1.0.1></td>
        <td>修改矩阵部分算子说明</td>
        <td>王炎生</td>
    </tr>
    <tr>
        <td>2026-01-27</td>
        <td><1.0.2></td>
        <td>修改卷积部分算子说明</td>
        <td>张洋洋</td>
    </tr>
    <tr>
        <td>2026-01-30</td>
        <td><1.0.2></td>
        <td>修改向量部分算子说明</td>
        <td>方雷</td>
    </tr>
    <tr>
        <td>2026-02-04</td>
        <td><1.0.3></td>
        <td>修正移位参数shift和取整的说明、修正向量除法的shift参数范围</td>
        <td>方雷</td>
    </tr>
</table>

# 1 VenusA平台Luna_lib介绍
---
Luna（ListenAI Universal Neural-network Accelerator），是聆思科技自主研发设计的包括了全新微指令集的DSP(Digital Signal Process)和NN(Neural Network)复合加速器。LUNA Lib是软件对于硬件加速功能的封装层，使用C语言结合LUNA自身微指令集编码实现的一组API函数，可以帮助应用和算法开发者实现高效的密集型运算，从功能上划分为向量、复向量、矩阵、FFT(Fast Fourier Transformation)、CNN（Convolutional Neural Networks）和MISC项（如激活函数、memcpy等）。它们的函数声明分别对应于下面的.h文件：
```
    luna_basic_math.h
    luna_complex_math.h
    luna_matrix_math.h
    luna_transform_math.h
    luna_cnn_math.h
    luna_misc_math.h
```
如果用户需要使用向量相关的功能，需要先包含luna_basic_math.h到工程中；如果要使用FFT相关的功能，需要先包含luna_transform_math.h到工程中。除了包含.h文件之外，还需要在链接时加上-lluna选项，同时保证libluna.a库文件放在链接器可以查找到的地方。
Luna_lib的函数输出数值范围根据输出类型做饱和处理（特殊说明除外），int8_t 饱和范围为`[-2^7, 2^7 -1]`，int16_t饱和范围为`[-2^15, 2^15 -1]`，int32_t饱和范围为`[-2^31, 2^31 -1]`等。
Luna_lib的函数输出shift右移除特殊说明外均按照```floor(x + 0.5)```作了四舍五入处理。
Luna_lib的函数输入数据可以是Sram、PSRAM、Flash，输出数据必须存放于Sram中，其中Flash起始地址为0x30000000，Sram起始地址为0x20020000，Psram起始地址为0x38000000；

# 2 VenusA平台Luna_lib API概览
---
表1列出了Luna_lib已支持的所有API
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">分类</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">函数名</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">描述</th>
    </tr>
    <tr>
        <th colspan="3", style="text-align:center; font-weight:bold; background-color:lightcyan;">向量</th>
    </tr>
    <tr>
        <td rowspan="9">向量相加</td>
        <td>luna_add_i8i8o8</td>
        <td>8bit向量相加输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_add_i8i8o16</td>
        <td>8bit向量相加输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_add_i16i16o8</td>
        <td>16bit向量相加输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_add_i16i16o16</td>
        <td>16bit向量相加输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_add_i16i16o32</td>
        <td>16bit向量相加输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_add_i32i32o8</td>
        <td>32bit向量相加输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_add_i32i32o16</td>
        <td>32bit向量相加输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_add_i32i32o32</td>
        <td>32bit向量相加输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_add_i32i32o64</td>
        <td>32bit向量相加输出64bit向量</td>
    </tr>
    <tr>
        <td rowspan="9">向量相减</td>
        <td>luna_sub_i8i8o8</td>
        <td>8bit向量相减输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_sub_i8i8o16</td>
        <td>8bit向量相减输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_sub_i16i16o8</td>
        <td>16bit向量相减输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_sub_i16i16o16</td>
        <td>16bit向量相减输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_sub_i16i16o32</td>
        <td>16bit向量相减输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_sub_i32i32o8</td>
        <td>32bit向量相减输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_sub_i32i32o16</td>
        <td>32bit向量相减输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_sub_i32i32o32</td>
        <td>32bit向量相减输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_sub_i32i32o64</td>
        <td>32bit向量相减输出64bit向量</td>
    </tr>
    <tr>
        <td rowspan="9">向量相乘</td>
        <td>luna_mul_i8i8o8</td>
        <td>8bit向量相乘输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_mul_i8i8o16</td>
        <td>8bit向量相乘输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_mul_i16i16o8</td>
        <td>16bit向量相乘输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_mul_i16i16o16</td>
        <td>16bit向量相乘输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_mul_i16i16o32</td>
        <td>16bit向量相乘输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_mul_i32i32o8</td>
        <td>32bit向量相乘输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_mul_i32i32o16</td>
        <td>32bit向量相乘输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_mul_i32i32o32</td>
        <td>32bit向量相乘输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_mul_i32i32o64</td>
        <td>32bit向量相乘输出64bit向量</td>
    </tr>
    <tr>
        <td rowspan="9">向量乘标量</td>
        <td>luna_scale_i8i8o8</td>
        <td>8bit向量乘以标量输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_scale_i8i8o16</td>
        <td>8bit向量乘以标量输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_scale_i16i16o8</td>
        <td>16bit向量乘以标量输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_scale_i16i16o16</td>
        <td>16bit向量乘以标量输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_scale_i16i16o32</td>
        <td>16bit向量乘以标量输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_scale_i32i32o8</td>
        <td>32bit向量乘以标量输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_scale_i32i32o16</td>
        <td>32bit向量乘以标量输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_scale_i32i32o32</td>
        <td>32bit向量乘以标量输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_scale_i32i32o64</td>
        <td>32bit向量乘以标量输出64bit向量</td>
    </tr>
    <tr>
        <td rowspan="10">向量內积</td>
        <td>luna_dot_prod_i8i8o8</td>
        <td>8bit向量内积输出8bit标量</td>
    </tr>
    <tr>
        <td>luna_dot_prod_i8i8o16</td>
        <td>8bit向量内积输出16bit标量</td>
    </tr>
    <tr>
        <td>luna_dot_prod_i8i8o32</td>
        <td>8bit向量内积输出32bit标量</td>
    </tr>
    <tr>
        <td>luna_dot_prod_i16i16o8</td>
        <td>16bit向量内积输出8bit标量</td>
    </tr>
    <tr>
        <td>luna_dot_prod_i16i16o16</td>
        <td>16bit向量内积输出16bit标量</td>
    </tr>
    <tr>
        <td>luna_dot_prod_i16i16o32</td>
        <td>16bit向量内积输出32bit标量</td>
    </tr>
    <tr>
        <td>luna_dot_prod_i32i32o8</td>
        <td>32bit向量内积输出8bit标量</td>
    </tr>
    <tr>
        <td>luna_dot_prod_i32i32o16</td>
        <td>32bit向量内积输出16bit标量</td>
    </tr>
    <tr>
        <td>luna_dot_prod_i32i32o32</td>
        <td>32bit向量内积输出32bit标量</td>
    </tr>
    <tr>
        <td>luna_dot_prod_i32i32o64</td>
        <td>32bit向量内积输出64bit标量</td>
    </tr>
    <tr>
        <td rowspan="9">向量加标量</td>
        <td>luna_offset_i8i8o8</td>
        <td>8bit向量加标量输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_offset_i8i8o16</td>
        <td>8bit向量加标量输出16bit向量</td>
    </tr>    
    <tr>
        <td>luna_offset_i16i16o8</td>
        <td>16bit向量加标量输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_offset_i16i16o16</td>
        <td>16bit向量加标量输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_offset_i16i16o32</td>
        <td>16bit向量加标量输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_offset_i32i32o8</td>
        <td>32bit向量加标量输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_offset_i32i32o16</td>
        <td>32bit向量加标量输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_offset_i32i32o32</td>
        <td>32bit向量加标量输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_offset_i32i32o64</td>
        <td>32bit向量加标量输出64bit向量</td>
    </tr>
    <tr>
        <td rowspan="10">向量求和</td>
        <td>luna_vector_sum_i8o8</td>
        <td>8bit向量求和输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_vector_sum_i8o16</td>
        <td>8bit向量求和输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_vector_sum_i8o32</td>
        <td>8bit向量求和输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_vector_sum_i16o8</td>
        <td>16bit向量求和输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_vector_sum_i16o16</td>
        <td>16bit向量求和输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_vector_sum_i16o32</td>
        <td>16bit向量求和输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_vector_sum_i32o8</td>
        <td>32bit向量求和输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_vector_sum_i32o16</td>
        <td>32bit向量求和输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_vector_sum_i32o32</td>
        <td>32bit向量求和输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_vector_sum_i32o64</td>
        <td>32bit向量求和输出64bit向量</td>
    </tr>
    <tr>
        <td rowspan="6">向量比较</td>
        <td>luna_cmp_vv_i8i8o8</td>
        <td>8bit向量与向量比较</td>
    </tr>
    <tr>
        <td>luna_cmp_vv_i16i16o16</td>
        <td>16bit向量与向量比较</td>
    </tr>
    <tr>
        <td>luna_cmp_vv_i32i32o32</td>
        <td>32bit向量与向量比较</td>
    </tr>
    <tr>
        <td>luna_cmp_vs_i8i8o8</td>
        <td>8bit向量与标量比较</td>
    </tr>
    <tr>
        <td>luna_cmp_vs_i16i16o16</td>
        <td>16bit向量与标量比较</td>
    </tr>
    <tr>
        <td>luna_cmp_vs_i32i32o32</td>
        <td>32bit向量与标量比较</td>
    </tr>
    <tr>
        <td rowspan="3">向量最大值</td>
        <td>luna_max_i8o32</td>
        <td>8bit向量求最大值</td>
    </tr>
    <tr>
        <td>luna_max_i16o32</td>
        <td>16bit向量求最大值</td>
    </tr>
    <tr>
        <td>luna_max_i32o32</td>
        <td>32bit向量求最大值</td>
    </tr>
    <tr>
        <td rowspan="3">向量最小值</td>
        <td>luna_min_i8o32</td>
        <td>8bit向量求最小值</td>
    </tr>
    <tr>
        <td>luna_min_i16o32</td>
        <td>16bit向量求最小值</td>
    </tr>
    <tr>
        <td>luna_min_i32o32</td>
        <td>32bit向量求最小值</td>
    </tr>
    <tr>
        <td rowspan="1">向量除法</td>
        <td>luna_div_i32i32o32</td>
        <td>32bit向量除法</td>
    </tr>
    <tr>
        <td rowspan="1">向量除标量</td>
        <td>luna_div_scalar_i32i32o32</td>
        <td>32bit向量除以scalar输出32bit向量结果</td>
    </tr>
    <tr>
        <td rowspan="9">向量加权求和</td>
        <td>luna_scale_add_i8i8o8</td>
        <td>8bit向量加权求和输出8bit向量结果</td>
    </tr>
    <tr>
        <td>luna_scale_add_i8i8o16</td>
        <td>8bit向量加权求和输出16bit向量结果</td>
    </tr>
    <tr>
        <td>luna_scale_add_i16i16o8</td>
        <td>16bit向量加权求和输出8bit向量结果</td>
    </tr>
    <tr>
        <td>luna_scale_add_i16i16o16</td>
        <td>16bit向量加权求和输出16bit向量结果</td>
    </tr>
    <tr>
        <td>luna_scale_add_i16i16o32</td>
        <td>16bit向量加权求和输出32bit向量结果</td>
    </tr>
    <tr>
        <td>luna_scale_add_i32i32o8</td>
        <td>32bit向量加权求和输出8bit向量结果</td>
    </tr>
    <tr>
        <td>luna_scale_add_i32i32o16</td>
        <td>32bit向量加权求和输出16bit向量结果</td>
    </tr>
    <tr>
        <td>luna_scale_add_i32i32o32</td>
        <td>32bit向量加权求和输出32bit向量结果</td>
    </tr>
    <tr>
        <td>luna_scale_add_i32i32o64</td>
        <td>32bit向量加权求和输出64bit向量结果</td>
    </tr>
    <tr>
        <td rowspan="1">向量开方</td>
        <td>luna_sqrt_i32o32</td>
        <td>32bit向量求开方输出32bit向量结果</td>
    </tr>
    <tr>
        <td rowspan="1">向量开方倒数</td>
        <td>luna_sqrt_rcp_i32o32</td>
        <td>32bit向量求开方的倒数输出32bit向量结果</td>
    </tr>
    <tr>
        <th colspan="3", style="text-align:center; font-weight:bold; background-color:lightcyan;">复向量</th>
    </tr>
    <tr>
        <td rowspan="8">复向量相乘</td>
        <td>luna_clx_mul_i32i32o8</td>
        <td>32bit复向量相乘输出8bit复向量</td>
    </tr>
    <tr>
        <td>luna_clx_mul_i32i32o16</td>
        <td>32bit复向量相乘输出16bit复向量</td>
    </tr>
    <tr>
        <td>luna_clx_mul_i32i32o32</td>
        <td>32bit复向量相乘输出32bit复向量</td>
    </tr>
    <tr>
        <td>luna_clx_conj_mul_i32i32o32</td>
        <td>32bit复向量乘共轭输出32bit复向量</td>
    </tr>
    <tr>
        <td>luna_clx_mul_real_i32i32o8</td>
        <td>32bit复向量乘实数输出8bit复向量</td>
    </tr>
    <tr>
        <td>luna_clx_mul_real_i32i32o16</td>
        <td>32bit复向量乘实数输出16bit复向量</td>
    </tr>
    <tr>
        <td>luna_clx_mul_real_i32i32o32</td>
        <td>32bit复向量乘实数输出32bit复向量</td>
    </tr>
    <tr>
        <td>luna_clx_mul_out_real_i32i32o32</td>
        <td>32bit复向量相乘输出32bit实数</td>
    </tr>
    <tr>
        <td rowspan="8">复向量求共轭</td>
        <td>luna_conjugate_i8o8</td>
        <td>8bit复向量求共轭输出8bit</td>
    </tr>
    <tr>
        <td>luna_conjugate_i8o16</td>
        <td>8bit复向量求共轭输出16bit</td>
    </tr>
    <tr>
        <td>luna_conjugate_i16o8</td>
        <td>16bit复向量求共轭输出8bit</td>
    </tr>
    <tr>
        <td>luna_conjugate_i16o16</td>
        <td>16bit复向量求共轭输出16bit</td>
    </tr>
    <tr>
        <td>luna_conjugate_i16o32</td>
        <td>16bit复向量求共轭输出32bit</td>
    </tr>
    <tr>
        <td>luna_conjugate_i32o8</td>
        <td>32bit复向量求共轭输出8bit</td>
    </tr>
    <tr>
        <td>luna_conjugate_i32o16</td>
        <td>32bit复向量求共轭输出16bit</td>
    </tr>
    <tr>
        <td>luna_conjugate_i32o32</td>
        <td>32bit复向量求共轭输出32bit</td>
    </tr>
    <tr>
        <td rowspan="2">复向量求能量</td>
        <td>luna_power_spectrum_i32o32</td>
        <td>32bit复向量求能量谱输出32bit</td>
    </tr>
    <tr>
        <td>luna_power_spectrum_i32o64</td>
        <td>32bit复向量求能量谱输出64bit</td>
    </tr>
    <tr>
        <th colspan="3", style="text-align:center; font-weight:bold; background-color:lightcyan;">矩阵</th>
    </tr>
    <tr>
        <td rowspan="9">矩阵乘</td>
        <td>luna_mat_mul_i8i8o8</td>
        <td>8bit矩阵相乘输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_i8i8o16</td>
        <td>8bit矩阵相乘输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_i8i8o32</td>
        <td>8bit矩阵相乘输出32bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_i16i16o8</td>
        <td>16bit矩阵相乘输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_i16i16o16</td>
        <td>16bit矩阵相乘输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_i16i16o32</td>
        <td>16bit矩阵相乘输出32bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_i32i32o8</td>
        <td>32bit矩阵相乘输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_i32i32o16</td>
        <td>32bit矩阵相乘输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_i32i32o32</td>
        <td>32bit矩阵相乘输出32bit矩阵</td>
    </tr>
    <tr>
        <td rowspan="9">拆分矩阵乘</td>
        <td>luna_split_mat_mul_i8i8o8</td>
        <td>8bit矩阵相乘输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_i8i8o16</td>
        <td>8bit矩阵相乘输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_i8i8o32</td>
        <td>8bit矩阵相乘输出32bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_i16i16o8</td>
        <td>16bit矩阵相乘输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_i16i16o16</td>
        <td>16bit矩阵相乘输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_i16i16o32</td>
        <td>16bit矩阵相乘输出32bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_i32i32o8</td>
        <td>32bit矩阵相乘输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_i32i32o16</td>
        <td>32bit矩阵相乘输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_i32i32o32</td>
        <td>32bit矩阵相乘输出32bit矩阵</td>
    </tr>
    <tr>
        <td rowspan="9">分块矩阵乘</td>
        <td>luna_mat_mul_inv_i8i8o8</td>
        <td>8bit矩阵相乘输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_inv_i8i8o16</td>
        <td>8bit矩阵相乘输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_inv_i8i8o32</td>
        <td>8bit矩阵相乘输出32bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_inv_i16i16o8</td>
        <td>16bit矩阵相乘输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_inv_i16i16o16</td>
        <td>16bit矩阵相乘输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_inv_i16i16o32</td>
        <td>16bit矩阵相乘输出32bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_inv_i32i32o8</td>
        <td>32bit矩阵相乘输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_inv_i32i32o16</td>
        <td>32bit矩阵相乘输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_mat_mul_inv_i32i32o32</td>
        <td>32bit矩阵相乘输出32bit矩阵</td>
    </tr>
    <tr>
        <td rowspan="9">group矩阵乘</td>
        <td>luna_group_mat_mul_i8i8o8</td>
        <td>8bit矩阵相乘输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_group_mat_mul_i8i8o16</td>
        <td>8bit矩阵相乘输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_group_mat_mul_i8i8o32</td>
        <td>8bit矩阵相乘输出32bit矩阵</td>
    </tr>
    <tr>
        <td>luna_group_mat_mul_i16i16o8</td>
        <td>16bit矩阵相乘输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_group_mat_mul_i16i16o16</td>
        <td>16bit矩阵相乘输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_group_mat_mul_i16i16o32</td>
        <td>16bit矩阵相乘输出32bit矩阵</td>
    </tr>
    <tr>
        <td>luna_group_mat_mul_i32i32o8</td>
        <td>32bit矩阵相乘输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_group_mat_mul_i32i32o16</td>
        <td>32bit矩阵相乘输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_group_mat_mul_i32i32o32</td>
        <td>32bit矩阵相乘输出32bit矩阵</td>
    </tr>
    <tr>
        <td rowspan="15">矩阵乘加bias</td>
        <td>luna_split_mat_mul_bias_i8i8i32o8</td>
        <td>8bit矩阵相乘加bias输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i8i8i32o16</td>
        <td>8bit矩阵相乘加bias输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i8i8i32o32</td>
        <td>8bit矩阵相乘加bias输出32bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i16i16i32o8</td>
        <td>16bit矩阵相乘加bias输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i16i16i32o16</td>
        <td>16bit矩阵相乘加bias输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i16i16i32o32</td>
        <td>16bit矩阵相乘加bias输出32bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i32i32i32o8</td>
        <td>32bit矩阵相乘加bias输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i32i32i32o16</td>
        <td>32bit矩阵相乘加bias输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i32i32i32o32</td>
        <td>32bit矩阵相乘加bias输出32bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i4i8i32o8</td>
        <td>4bit矩阵乘8bit矩阵加bias输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i4i8i32o16</td>
        <td>4bit矩阵乘8bit矩阵加bias输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i4i8i32o32</td>
        <td>4bit矩阵乘8bit矩阵加bias输出32bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i8i4i32o8</td>
        <td>8bit矩阵乘4bit矩阵加bias输出8bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i8i4i32o16</td>
        <td>8bit矩阵乘4bit矩阵加bias输出16bit矩阵</td>
    </tr>
    <tr>
        <td>luna_split_mat_mul_bias_i8i4i32o32</td>
        <td>8bit矩阵乘4bit矩阵加bias输出32bit矩阵</td>
    </tr>
    <tr>
        <td rowspan="3">矩阵转置</td>
        <td>luna_mat_trans_i8o8</td>
        <td>8bit矩阵转置</td>
    </tr>
    <tr>
        <td>luna_mat_trans_i16o16</td>
        <td>16bit矩阵转置</td>
    </tr>
    <tr>
        <td>luna_mat_trans_i32o32</td>
        <td>32bit矩阵转置</td>
    </tr>
    <tr>
        <td rowspan="3">拆分矩阵转置</td>
        <td>luna_split_mat_trans_i8o8</td>
        <td>8bit矩阵转置</td>
    </tr>
    <tr>
        <td>luna_split_mat_trans_i16o16</td>
        <td>16bit矩阵转置</td>
    </tr>
    <tr>
        <td>luna_split_mat_trans_i32o32</td>
        <td>32bit矩阵转置</td>
    </tr>
    <tr>
        <td rowspan="3">分块矩阵转置</td>
        <td>luna_mat_trans_inv_i8o8</td>
        <td>8bit矩阵转置</td>
    </tr>
    <tr>
        <td>luna_mat_trans_inv_i16o16</td>
        <td>16bit矩阵转置</td>
    </tr>
    <tr>
        <td>luna_mat_trans_inv_i32o32</td>
        <td>32bit矩阵转置</td>
    </tr>
    <tr>
        <td rowspan="3">三维转置</td>
        <td>luna_trans_axis_i8o8</td>
        <td>8bit三维转置</td>
    </tr>
    <tr>
        <td>luna_trans_axis_i16o16</td>
        <td>16bit三维转置</td>
    </tr>
    <tr>
        <td>luna_trans_axis_i32o32</td>
        <td>32bit三维转置</td>
    </tr>
    <tr>
        <td rowspan="3">三维拷贝</td>
        <td>luna_mat_copy_i8o8</td>
        <td>8bit三维转置</td>
    </tr>
    <tr>
        <td>luna_mat_copy_i16o16</td>
        <td>16bit三维转置</td>
    </tr>
    <tr>
        <td>luna_mat_copy_i32o32</td>
        <td>32bit三维转置</td>
    </tr>
    <tr>
        <th colspan="3", style="text-align:center; font-weight:bold; background-color:lightcyan;">卷积</th>
    </tr>
    <tr>
        <td rowspan="12">卷积</td>
        <td>luna_conv1d_i8i4o8</td>
        <td>1d卷积，输入8bit，kernel 4bit卷积，输出结果8bit</td>
    </tr>
    <tr>
        <td>luna_conv1d_i8i4o16</td>
        <td>1d卷积，输入8bit，kernel 4bit卷积，输出结果16bit</td>
    </tr>
    <tr>
        <td>luna_conv1d_i8i4o32</td>
        <td>1d卷积，输入8bit，kernel 4bit卷积，输出结果32bit</td>
    </tr>
    <tr>
        <td>luna_conv1d_i8i8o8</td>
        <td>1d卷积，输入8bit，kernel 8bit卷积，输出结果8bit</td>
    </tr>
    <tr>
        <td>luna_conv1d_i8i8o16</td>
        <td>1d卷积，输入8bit，kernel 8bit卷积，输出结果16bit</td>
    </tr>
    <tr>
        <td>luna_conv1d_i8i8o32</td>
        <td>1d卷积，输入8bit，kernel 8bit卷积，输出结果32bit</td>
    </tr>
    <tr>
        <td>luna_conv2d_i8i4o8</td>
        <td>2d卷积，输入8bit，kernel 4bit卷积，输出结果8bit</td>
    </tr>
    <tr>
        <td>luna_conv2d_i8i4o16</td>
        <td>2d卷积，输入8bit，kernel 4bit卷积，输出结果16bit</td>
    </tr>
    <tr>
        <td>luna_conv2d_i8i4o32</td>
        <td>2d卷积，输入8bit，kernel 4bit卷积，输出结果32bit</td>
    </tr>
    <tr>
        <td>luna_conv2d_i8i8o8</td>
        <td>2d卷积，输入8bit，kernel 8bit卷积，输出结果8bit</td>
    </tr>
    <tr>
        <td>luna_conv2d_i8i8o16</td>
        <td>2d卷积，输入8bit，kernel 8bit卷积，输出结果16bit</td>
    </tr>
    <tr>
        <td>luna_conv2d_i8i8o32</td>
        <td>2d卷积，输入8bit，kernel 8bit卷积，输出结果32bit</td>
    </tr>
    <tr>
        <td rowspan="12">depthwise卷积</td>
        <td>luna_depthwise1d_i8i4o8</td>
        <td>depthwise1d，输入8bit，kernel 4bit depthwise，输出结果8bit</td>
    </tr>
    <tr>
        <td>luna_depthwise1d_i8i4o16</td>
        <td>depthwise1d，输入8bit，kernel 4bit depthwise，输出结果16bit</td>
    </tr>
    <tr>
        <td>luna_depthwise1d_i8i4o32</td>
        <td>depthwise1d，输入8bit，kernel 4bit depthwise，输出结果32bit</td>
    </tr>
    <tr>
        <td>luna_depthwise1d_i8i8o8</td>
        <td>depthwise1d，输入8bit，kernel 8bit depthwise，输出结果8bit</td>
    </tr>
    <tr>
        <td>luna_depthwise1d_i8i8o16</td>
        <td>depthwise1d，输入8bit，kernel 8bit depthwise，输出结果16bit</td>
    </tr>
    <tr>
        <td>luna_depthwise1d_i8i8o32</td>
        <td>depthwise1d，输入8bit，kernel 8bit depthwise，输出结果32bit</td>
    </tr>
    <tr>
        <td>luna_depthwise2d_i8i4o8</td>
        <td>depthwise2d，输入8bit，kernel 4bit depthwise，输出结果8bit</td>
    </tr>
    <tr>
        <td>luna_depthwise2d_i8i4o16</td>
        <td>depthwise2d，输入8bit，kernel 4bit depthwise，输出结果16bit</td>
    </tr>
    <tr>
        <td>luna_depthwise2d_i8i4o32</td>
        <td>depthwise2d，输入8bit，kernel 4bit depthwise，输出结果32bit</td>
    </tr>
    <tr>
        <td>luna_depthwise2d_i8i8o8</td>
        <td>depthwise2d，输入8bit，kernel 8bit depthwise，输出结果8bit</td>
    </tr>
    <tr>
        <td>luna_depthwise2d_i8i8o16</td>
        <td>depthwise2d，输入8bit，kernel 8bit depthwise，输出结果16bit</td>
    </tr>
    <tr>
        <td>luna_depthwise2d_i8i8o32</td>
        <td>depthwise2d，输入8bit，kernel 8bit depthwise，输出结果32bit</td>
    </tr>
    <tr>
        <td rowspan="12">反卷积</td>
        <td>luna_deconv1d_i8i4o8</td>
        <td>deconv1d，输入8bit，kernel 4bit反卷积，输出结果8bit</td>
    </tr>
    <tr>
        <td>luna_deconv1d_i8i4o16</td>
        <td>deconv1d，输入8bit，kernel 4bit反卷积，输出结果16bit</td>
    </tr>
    <tr>
        <td>luna_deconv1d_i8i4o32</td>
        <td>deconv1d，输入8bit，kernel 4bit反卷积，输出结果32bit</td>
    </tr>
    <tr>
        <td>luna_deconv1d_i8i8o8</td>
        <td>deconv1d，输入8bit，kernel 8bit反卷积，输出结果8bit</td>
    </tr>
    <tr>
        <td>luna_deconv1d_i8i8o16</td>
        <td>deconv1d，输入8bit，kernel 8bit反卷积，输出结果16bit</td>
    </tr>
    <tr>
        <td>luna_deconv1d_i8i8o32</td>
        <td>deconv1d，输入8bit，kernel 8bit反卷积，输出结果32bit</td>
    </tr>
    <tr>
        <td>luna_deconv2d_i8i4o8</td>
        <td>deconv2d，输入8bit，kernel 4bit反卷积，输出结果8bit</td>
    </tr>
    <tr>
        <td>luna_deconv2d_i8i4o16</td>
        <td>deconv2d，输入8bit，kernel 4bit反卷积，输出结果16bit</td>
    </tr>
    <tr>
        <td>luna_deconv2d_i8i4o32</td>
        <td>deconv2d，输入8bit，kernel 4bit反卷积，输出结果32bit</td>
    </tr>
    <tr>
        <td>luna_deconv2d_i8i8o8</td>
        <td>deconv2d，输入8bit，kernel 8bit反卷积，输出结果8bit</td>
    </tr>
    <tr>
        <td>luna_deconv2d_i8i8o16</td>
        <td>deconv2d，输入8bit，kernel 8bit反卷积，输出结果16bit</td>
    </tr>
    <tr>
        <td>luna_deconv2d_i8i8o32</td>
        <td>deconv2d，输入8bit，kernel 8bit反卷积，输出结果32bit</td>
    </tr>
    <tr>
        <td rowspan="8">Pooling</td>
        <td>luna_max_pooling1d_i8o8</td>
        <td>求最大值的pooling</td>
    </tr>
    <tr>
        <td>luna_mean_pooling1d_i8o8</td>
        <td>求平均值的pooling，输出8bit</td>
    </tr>
    <tr>
        <td>luna_mean_pooling1d_i8o16</td>
        <td>求平均值的pooling，输出16bit</td>
    </tr>
    <tr>
        <td>luna_mean_pooling1d_i8o32</td>
        <td>求平均值的pooling，输出32bit</td>
    </tr>
    <tr>
        <td>luna_max_pooling2d_i8o8</td>
        <td>求最大值的pooling</td>
    </tr>
    <tr>
        <td>luna_mean_pooling2d_i8o8</td>
        <td>求平均值的pooling，输出8bit</td>
    </tr>
    <tr>
        <td>luna_mean_pooling2d_i8o16</td>
        <td>求平均值的pooling，输出16bit</td>
    </tr>
    <tr>
        <td>luna_mean_pooling2d_i8o32</td>
        <td>求平均值的pooling，输出32bit</td>
    </tr>
    <tr>
        <th colspan="3", style="text-align:center; font-weight:bold; background-color:lightcyan;">FFT</th>
    </tr>
    <tr>
        <td rowspan="2">复数FFT/IFFT</td>
        <td>luna_cfft_i32o32</td>
        <td>复数FFT输出为实虚交替</td>
    </tr>
    <tr>
        <td>luna_cifft_i32o32</td>
        <td>复数IFFT输出为实虚交替</td>
    </tr>
    <tr>
        <td rowspan="2">实数FFT/IFFT</td>
        <td>luna_rfft_i32o32</td>
        <td>实数FFT输入全长实数，输出半长复数</td>
    </tr>
    <tr>
        <td>luna_rifft_i32o32</td>
        <td>实数IFFT输入半长复数，输出全长实数</td>
    </tr>
    <tr>
        <th colspan="3", style="text-align:center; font-weight:bold; background-color:lightcyan;">MISC</th>
    </tr>
    <tr>
        <td rowspan="9">RELU</td>
        <td>luna_relu_i8o8</td>
        <td>8bit向量Relu输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_relu_i8o16</td>
        <td>8bit向量Relu输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_relu_i8o32</td>
        <td>8bit向量Relu输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_relu_i16o8</td>
        <td>16bit向量Relu输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_relu_i16o16</td>
        <td>16bit向量Relu输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_relu_i16o32</td>
        <td>16bit向量Relu输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_relu_i32o8</td>
        <td>32bit向量Relu输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_relu_i32o16</td>
        <td>32bit向量Relu输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_relu_i32o32</td>
        <td>32bit向量Relu输出32bit向量</td>
    </tr>
    <tr>
        <td rowspan="9">PRELU</td>
        <td>luna_prelu_i8o8</td>
        <td>8bit向量PRelu输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_prelu_i8o16</td>
        <td>8bit向量PRelu输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_prelu_i8o32</td>
        <td>8bit向量PRelu输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_prelu_i16o8</td>
        <td>16bit向量PRelu输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_prelu_i16o16</td>
        <td>16bit向量PRelu输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_prelu_i16o32</td>
        <td>16bit向量PRelu输出32bit向量</td>
    </tr>
    <tr>
        <td>luna_prelu_i32o8</td>
        <td>32bit向量PRelu输出8bit向量</td>
    </tr>
    <tr>
        <td>luna_prelu_i32o16</td>
        <td>32bit向量PRelu输出16bit向量</td>
    </tr>
    <tr>
        <td>luna_prelu_i32o32</td>
        <td>32bit向量PRelu输出32bit向量</td>
    </tr>
    <tr>
        <td rowspan="14">激活函数</td>
        <td>luna_sigmoid_i32o8</td>
        <td>sigmoid，输出8bit</td>
    </tr>
    <tr>
        <td>luna_sigmoid_i32o16</td>
        <td>sigmoid，输出16bit</td>
    </tr>
    <tr>
        <td>luna_sigmoid_i32o32</td>
        <td>sigmoid，输出32bit</td>
    </tr>
    <tr>
        <td>luna_tanh_i32o8</td>
        <td>tanh，输出8bit</td>
    </tr>
    <tr>
        <td>luna_tanh_i32o16</td>
        <td>tanh，输出16bit</td>
    </tr>
    <tr>
        <td>luna_tanh_i32o32</td>
        <td>tanh，输出32bit</td>
    </tr>
    <tr>
        <td>luna_swish_i32o8</td>
        <td>swish，输出8bit</td>
    </tr>
    <tr>
        <td>luna_swish_i32o16</td>
        <td>swish，输出16bit</td>
    </tr>
    <tr>
        <td>luna_swish_i32o32</td>
        <td>swish，输出32bit</td>
    </tr>
    <tr>
        <td>luna_gelu_i32o8</td>
        <td>gelu，输出8bit</td>
    </tr>
    <tr>
        <td>luna_gelu_i32o16</td>
        <td>gelu，输出16bit</td>
    </tr>
    <tr>
        <td>luna_gelu_i32o32</td>
        <td>gelu，输出32bit</td>
    </tr>
    <tr>
        <td>luna_relux_i8o8</td>
        <td>relux，输入8bit，输出8bit</td>
    </tr>
    <tr>
        <td>luna_relux_i32o8</td>
        <td>relux，输入32bit，输出8bit</td>
    </tr>
    <tr>
        <td rowspan="4">内存操作</td>
        <td>luna_memcpy_i8o8</td>
        <td>memcpy</td>
    </tr>
    <tr>
        <td>luna_memset_i8o8</td>
        <td>8bit memset</td>
    </tr>
    <tr>
        <td>luna_memset_i16o16</td>
        <td>16bit memset</td>
    </tr>
    <tr>
        <td>luna_memset_i32o32</td>
        <td>32bit memset</td>
    </tr>
    <tr>
        <td rowspan="3">自定义查表</td>
        <td>luna_lut_i8o8</td>
        <td>8bit查表</td>
    </tr>
    <tr>
        <td>luna_lut_i16o16</td>
        <td>16bit查表</td>
    </tr>
    <tr>
        <td>luna_lut_i32o32</td>
        <td>32bit查表</td>
    </tr>
    <tr>
        <td rowspan="4">gpdma操作</td>
        <td>luna_gpdma_start</td>
        <td>gpdma start</td>
    </tr>
    <tr>
        <td>luna_gpdma_wait</td>
        <td>gpdma wait</td>
    </tr>
    <tr>
        <td>luna_gpdma2d_start</td>
        <td>gpdma2d start</td>
    </tr>
    <tr>
        <td>luna_gpdma2d_wait</td>
        <td>gpdma2d wait</td>
    </tr>
    <tr>
        <td rowspan="1">指数函数</td>
        <td>luna_exp_i32o32</td>
        <td>e的x次方</td>
    </tr>
    <tr>
        <td rowspan="1">softmax函数</td>
        <td>luna_softmax_i32o32</td>
        <td>用于计算softmax</td>
    </tr>
</table>


# 3 VenusA平台Luna_lib API接口定义
---
## 3.1 向量
### 3.1.1 向量加法
公式定义如下：
> $$
> C(i) = A(i) + B(i), 0 ≤ i < length(A)
> $$

接口声明如下：
```
int32_t luna_add_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_add_i8i8o16(const int8_t* src1, const int8_t* src2, int16_t* dst, uint32_t size, uint32_t shift);
int32_t luna_add_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t size, uint32_t shift)
int32_t luna_add_i16i16o16(const int16_t* src1, const int16_t* src2, int16_t* dst, uint32_t size, uint32_t shift);
int32_t luna_add_i16i16o32(const int16_t* src1, const int16_t* src2, int32_t* dst, uint32_t size, uint32_t shift);
int32_t luna_add_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_add_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_add_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_add_i32i32o64(const int32_t *src1, const int32_t *src2, int64_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 两个输入的内存类型需要保持一致，支持输入输出地址相同（输出数据类型小于等于输入数据类型）

#### 3.1.1.1 `luna_add_i8i8o8`
**API声明如下**
`int32_t luna_add_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相加。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为8bit;
- `*src2`：[in]第二个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.1.2 `luna_add_i8i8o16`
**API声明如下**
`int32_t luna_add_i8i8o16(const int8_t* src1, const int8_t* src2, int16_t* dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相加。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为8bit;
- `*src2`：[in]第二个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.1.3 `luna_add_i16i16o8`
**API声明如下**
`int32_t luna_add_i16i16o8(const int16_t* src1, const int16_t* src2, int8_t* dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相加。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.1.4 `luna_add_i16i16o16`
**API声明如下**
`int32_t luna_add_i16i16o16(const int16_t* src1, const int16_t* src2, int16_t* dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相加。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.1.5 `luna_add_i16i16o32`
**API声明如下**
`int32_t luna_add_i16i16o32(const int16_t* src1, const int16_t* src2, int32_t* dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相加。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.1.6 `luna_add_i32i32o8`
**API声明如下**
`int32_t luna_add_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相加。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.1.7 `luna_add_i32i32o16`
**API声明如下**
`int32_t luna_add_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相加。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.1.8 `luna_add_i32i32o32`
**API声明如下**
`int32_t luna_add_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相加。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.1.9 `luna_add_i32i32o64`
**API声明如下**
`int32_t luna_add_i32i32o64(const int32_t *src1, const int32_t *src2, int64_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相加。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为64bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.1.2 向量减法
公式定义如下：
> $$
> C(i) = A(i) - B(i), 0 ≤ i < length(A)
> $$

接口声明如下：
```
int32_t luna_sub_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_sub_i8i8o16(const int8_t* src1, const int8_t* src2, int16_t* dst, uint32_t size, uint32_t shift);
int32_t luna_sub_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t size, uint32_t shift)
int32_t luna_sub_i16i16o16(const int16_t* src1, const int16_t* src2, int16_t* dst, uint32_t size, uint32_t shift);
int32_t luna_sub_i16i16o32(const int16_t* src1, const int16_t* src2, int32_t* dst, uint32_t size, uint32_t shift);
int32_t luna_sub_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_sub_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_sub_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_sub_i32i32o64(const int32_t *src1, const int32_t *src2, int64_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>仅支持右移位</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：**  两个输入的内存类型需要保持一致，支持输入输出地址相同（输出数据类型小于等于输入数据类型）

#### 3.1.2.1 `luna_sub_i8i8o8`
**API声明如下**
`int32_t luna_sub_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相减。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为8bit;
- `*src2`：[in]第二个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.2.2 `luna_sub_i8i8o16`
**API声明如下**
`int32_t luna_sub_i8i8o16(const int8_t *src1, const int8_t *src2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相减。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为8bit;
- `*src2`：[in]第二个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.2.3 `luna_sub_i16i16o8`
**API声明如下**
`int32_t luna_sub_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相减。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.2.4 `luna_sub_i16i16o16`
**API声明如下**
`int32_t luna_sub_i16i16o16(const int16_t* src1, const int16_t* src2, int16_t* dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相减。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.2.5 `luna_sub_i16i16o32`
**API声明如下**
`int32_t luna_sub_i16i16o32(const int16_t* src1, const int16_t* src2, int32_t* dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相减。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.2.6 `luna_sub_i32i32o8`
**API声明如下**
`int32_t luna_sub_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相减。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.2.7 `luna_sub_i32i32o16`
**API声明如下**
`int32_t luna_sub_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相减。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.2.8 `luna_sub_i32i32o32`
**API声明如下**
`int32_t luna_sub_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相减。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.2.8 `luna_sub_i32i32o64`
**API声明如下**
`int32_t luna_sub_i32i32o64(const int32_t *src1, const int32_t *src2, int64_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相减。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为64bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.1.3 向量乘法
公式定义如下：
> $$
> C(i) = A(i) * B(i), 0 ≤ i < length(A)
> $$

接口声明如下：
```
int32_t luna_mul_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_mul_i8i8o16(const int8_t *src1, const int8_t *src2, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_mul_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_mul_i16i16o16(const int16_t *src1, const int16_t *src2, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_mul_i16i16o32(const int16_t *src1, const int16_t *src2, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_mul_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_mul_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_mul_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_mul_i32i32o64(const int32_t *src1, const int32_t *src2, int64_t *dst, uint32_t size, uint32_t shift);

```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移位</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 两个输入的内存类型需要保持一致，支持输入输出地址相同（输出数据类型小于等于输入数据类型）

#### 3.1.3.1 `luna_mul_i8i8o8`
**API声明如下**
`int32_t luna_mul_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相乘。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为8bit;
- `*src2`：[in]第二个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.3.2 `luna_mul_i8i8o16`
**API声明如下**
`int32_t luna_mul_i8i8o16(const int8_t *src1, const int8_t *src2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相乘。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为8bit;
- `*src2`：[in]第二个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.3.3 `luna_mul_i16i16o8`
**API声明如下**
`int32_t luna_mul_i16i16o8(const int16_t* src1, const int16_t* src2, int8_t* dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相乘。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.3.4 `luna_mul_i16i16o16`
**API声明如下**
`int32_t luna_mul_i16i16o16(const int16_t* src1, const int16_t* src2, int16_t* dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相乘。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.3.5 `luna_mul_i16i16o32`
**API声明如下**
`int32_t luna_mul_i16i16o32(const int16_t* src1, const int16_t* src2, int32_t* dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相乘。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.3.6 `luna_mul_i32i32o8`
**API声明如下**
`int32_t luna_mul_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相乘。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.3.7 `luna_mul_i32i32o16`
**API声明如下**
`int32_t luna_mul_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相乘。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.3.8 `luna_mul_i32i32o32`
**API声明如下**
`int32_t luna_mul_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相乘。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.3.9 `luna_mul_i32i32o64`
**API声明如下**
`int32_t luna_mul_i32i32o64(const int32_t *src1, const int32_t *src2, int64_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量相乘。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为64bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.1.4 向量內积
公式定义如下：
> $$
> dot(A,B)=\sum\limits_{i=0}^{N-1}, N=length(A)
> $$

接口声明如下：
```
int32_t luna_dot_prod_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_dot_prod_i8i8o16(const int8_t *src1, const int8_t *src2, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_dot_prod_i8i8o32(const int8_t *src1, const int8_t *src2, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_dot_prod_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_dot_prod_i16i16o16(const int16_t *src1, const int16_t *src2, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_dot_prod_i16i16o32(const int16_t *src1, const int16_t *src2, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_dot_prod_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_dot_prod_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_dot_prod_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_dot_prod_i32i32o64(const int32_t *src1, const int32_t *src2, int64_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 两个输入的内存类型需要保持一致，支持输入输出地址相同

#### 3.1.4.1 `luna_dot_prod_i8i8o8`
**API声明如下**
`int32_t luna_dot_prod_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量內积。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为8bit;
- `*src2`：[in]第二个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出结果起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.4.2 `luna_dot_prod_i8i8o16`
**API声明如下**
`int32_t luna_dot_prod_i8i8o16(const int8_t *src1, const int8_t *src2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量內积。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为8bit;
- `*src2`：[in]第二个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出结果起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.4.3 `luna_dot_prod_i8i8o32`
**API声明如下**
`int32_t luna_dot_prod_i8i8o32(const int8_t *src1, const int8_t *src2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量內积。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为8bit;
- `*src2`：[in]第二个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出结果起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.4.4 `luna_dot_prod_i16i16o8`
**API声明如下**
`int32_t luna_dot_prod_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量內积。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出结果起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.4.5 `luna_dot_prod_i16i16o16`
**API声明如下**
`int32_t luna_dot_prod_i16i16o16(const int16_t *src1, const int16_t *src2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量內积。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出结果起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.4.6 `luna_dot_prod_i16i16o32`
**API声明如下**
`int32_t luna_dot_prod_i16i16o32(const int16_t *src1, const int16_t *src2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量內积。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出结果起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.4.7 `luna_dot_prod_i32i32o8`
**API声明如下**
`int32_t luna_dot_prod_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量內积。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出结果起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.4.8 `luna_dot_prod_i32i32o16`
**API声明如下**
`int32_t luna_dot_prod_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量內积。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出结果起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.4.9 `luna_dot_prod_i32i32o32`
**API声明如下**
`int32_t luna_dot_prod_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量內积。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出结果起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.4.10 `luna_dot_prod_i32i32o64`
**API声明如下**
`int32_t luna_dot_prod_i32i32o64(const int32_t *src1, const int32_t *src2, int64_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算两个向量內积。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出结果起始地址，元素均为64bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.1.5 向量加标量
公式定义如下：
> $$
> C(i) = A(i) + offset, 0 ≤ i < length(A)
> $$

接口声明如下：
```
int32_t luna_offset_i8i8o8(const int8_t *src, const int8_t offset, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_offset_i8i8o16(const int8_t *src, const int8_t offset, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_offset_i16i16o8(const int16_t *src, const int16_t offset, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_offset_i16i16o16(const int16_t *src, const int16_t offset, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_offset_i16i16o32(const int16_t *src, const int16_t offset, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_offset_i32i32o8(const  int32_t *src, const int32_t offset, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_offset_i32i32o16(const  int32_t *src, const int32_t offset, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_offset_i32i32o32(const  int32_t *src, const int32_t offset, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_offset_i32i32o64(const  int32_t *src, const int32_t offset, int64_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>右移位</td>
        <td>右移位</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 两个输入的内存类型需要保持一致，支持输入输出地址相同（输出数据类型小于等于输入数据类型）

#### 3.1.5.1 `luna_offset_i8i8o8`
**API声明如下**
`int32_t luna_offset_i8i8o8(const int8_t *src, const int8_t offset, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量加标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为8bit;
- `offset`：[in]标量值，8bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.5.2 `luna_offset_i8i8o16`
**API声明如下**
`int32_t luna_offset_i8i8o16(const int8_t *src, const int8_t offset, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量加标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为8bit;
- `offset`：[in]标量值，8bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.5.3 `luna_offset_i16i16o8`
**API声明如下**
`int32_t luna_offset_i16i16o8(const int16_t *src, const int16_t offset, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量加标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为16bit;
- `offset`：[in]标量值，16bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.5.4 `luna_offset_i16i16o16`
**API声明如下**
`int32_t luna_offset_i16i16o16(const int16_t *src, const int16_t offset, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量加标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为16bit;
- `offset`：[in]标量值，16bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.5.5 `luna_offset_i16i16o32`
**API声明如下**
`int32_t luna_offset_i16i16o32(const int16_t *src, const int16_t offset, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量加标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为16bit;
- `offset`：[in]标量值，16bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.5.6 `luna_offset_i32i32o8`
**API声明如下**
`int32_t luna_offset_i32i32o8(const  int32_t *src, const int32_t offset, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量加标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `offset`：[in]标量值，32bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.5.7 `luna_offset_i32i32o16`
**API声明如下**
`int32_t luna_offset_i32i32o16(const  int32_t *src, const int32_t offset, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量加标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `offset`：[in]标量值，32bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.5.8 `luna_offset_i32i32o32`
**API声明如下**
`int32_t luna_offset_i32i32o32(const  int32_t *src, const int32_t offset, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量加标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `offset`：[in]标量值，32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.1.5.9 `luna_offset_i32i32o64`
**API声明如下**
`int32_t luna_offset_i32i32o64(const  int32_t *src, const int32_t offset, int64_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量加标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `offset`：[in]标量值，32bit;
- `*dst`：[out]输出向量起始地址，元素均为64bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.1.6 向量乘标量
公式定义如下：
> $$
> C(i) = A(i) * scalar, 0 ≤ i < length(A)
> $$

接口声明如下：
```
int32_t luna_scale_i8i8o8(const int8_t *src1, const int8_t scalar, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_i8i8o16(const int8_t *src1, const int8_t scalar, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_i16i16o8(const int16_t *src1, const int16_t scalar, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_i16i16o16(const int16_t *src1, const int16_t scalar, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_i16i16o32(const int16_t *src1, const int16_t scalar, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_i32i32o8(const int32_t *src1, const int32_t scalar, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_i32i32o16(const int32_t *src1, const int32_t scalar, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_i32i32o32(const int32_t *src1, const int32_t scalar, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_i32i32o64(const int32_t *src1, const int32_t scalar, int64_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 两个输入的内存类型需要保持一致，支持输入输出地址相同（输出数据类型小于等于输入数据类型）

#### 3.1.6.1 `luna_scale_i8i8o8`
**API声明如下**
`int32_t luna_scale_i8i8o8(const int8_t *src1, const int8_t scalar, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为8bit;
- `scalar`：[in]标量值，8bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.6.2 `luna_scale_i8i8o16`
**API声明如下**
`int32_t luna_scale_i8i8o16(const int8_t *src1, const int8_t scalar, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为8bit;
- `scalar`：[in]标量值，8bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.6.3 `luna_scale_i16i16o8`
**API声明如下**
`int32_t luna_scale_i16i16o8(const int16_t *src1, const int16_t scalar, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为16bit;
- `scalar`：[in]标量值，16bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.6.4 `luna_scale_i16i16o16`
**API声明如下**
`int32_t luna_scale_i16i16o16(const int16_t *src1, const int16_t scalar, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为16bit;
- `scalar`：[in]标量值，16bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.6.5 `luna_scale_i16i16o32`
**API声明如下**
`int32_t luna_scale_i16i16o32(const int16_t *src1, const int16_t scalar, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为16bit;
- `scalar`：[in]标量值，16bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.6.6 `luna_scale_i32i32o8`
**API声明如下**
`int32_t luna_scale_i32i32o8(const int32_t *src1, const int32_t scalar, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `scalar`：[in]标量值，32bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.6.7 `luna_scale_i32i32o16`
**API声明如下**
`int32_t luna_scale_i32i32o16(const int32_t *src1, const int32_t scalar, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `scalar`：[in]标量值，32bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.6.8 `luna_scale_i32i32o32`
**API声明如下**
`int32_t luna_scale_i32i32o32(const int32_t *src1, const int32_t scalar, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `scalar`：[in]标量值，32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.6.9 `luna_scale_i32i32o64`
**API声明如下**
`int32_t luna_scale_i32i32o64(const int32_t *src1, const int32_t scalar, int64_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `scalar`：[in]标量值，32bit;
- `*dst`：[out]输出向量起始地址，元素均为64bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.1.7 向量求和
公式定义如下：
> $$
> Y(i) = {\sum_{i=0}^{N-1}X(i) }
> $$

接口声明如下：
```
int32_t luna_vector_sum_i8o8(const int8_t *src, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_vector_sum_i8o16(const int8_t *src, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_vector_sum_i8o32(const int8_t *src, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_vector_sum_i16o8(const int16_t *src, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_vector_sum_i16o16(const int16_t *src, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_vector_sum_i16o32(const int16_t *src, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_vector_sum_i32o8(const int32_t *src, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_vector_sum_i32o16(const int32_t *src, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_vector_sum_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_vector_sum_i32o64(const int32_t *src, int64_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同（输出数据类型小于等于输入数据类型）

#### 3.1.7.1 `luna_vector_sum_i8o8`
**API声明如下**
`int32_t luna_vector_sum_i8o8(const int8_t *src, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量求和。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.2 `luna_vector_sum_i8o16`
**API声明如下**
`int32_t luna_vector_sum_i8o16(const int8_t *src, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量求和。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.3 `luna_vector_sum_i8o32`
**API声明如下**
`int32_t luna_vector_sum_i8o32(const int8_t *src, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量求和。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.4 `luna_vector_sum_i16o8`
**API声明如下**
`int32_t luna_vector_sum_i16o8(const int16_t *src, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量求和。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.5 `luna_vector_sum_i16o16`
**API声明如下**
`int32_t luna_vector_sum_i16o16(const int16_t *src, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量求和。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.6 `luna_vector_sum_i16o32`
**API声明如下**
`int32_t luna_vector_sum_i16o32(const int16_t *src, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量求和。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.7 `luna_vector_sum_i32o8`
**API声明如下**
`int32_t luna_vector_sum_i32o8(const int32_t *src, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量求和。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.8 `luna_vector_sum_i32o16`
**API声明如下**
`int32_t luna_vector_sum_i32o16(const int32_t *src, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量求和。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.9 `luna_vector_sum_i32o32`
**API声明如下**
`int32_t luna_vector_sum_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量求和。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.10 `luna_vector_sum_i32o64`
**API声明如下**
`int32_t luna_vector_sum_i32o64(const int32_t *src, int64_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量求和。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为64bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.1.7 向量比较
公式定义如下：
> $$
> mode=0: C(i) = A(i) > B(i) ? 1 : 0 \\
> mode=1: C(i) = A(i) ≥ B(i) ? 1 : 0 \\
> mode=2: C(i) = A(i) < B(i) ? 1 : 0 \\
> mode=3: C(i) = A(i) ≤ B(i) ? 1 : 0 \\
> mode=4: C(i) = A(i) = B(i) ? 1 : 0 \\
> $$

接口声明如下：
```
int32_t luna_cmp_vv_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t size, uint32_t cmp_mode);
int32_t luna_cmp_vv_i16i16o16(const int16_t *src1, const int16_t *src2, int16_t *dst, uint32_t size, uint32_t cmp_mode);
int32_t luna_cmp_vv_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t cmp_mode);
int32_t luna_cmp_vs_i8i8o8(const int8_t *src1, const int8_t scalar, int8_t *dst, uint32_t size, uint32_t cmp_mode);
int32_t luna_cmp_vs_i16i16o16(const int16_t *src1, const int16_t scalar, int16_t *dst, uint32_t size, uint32_t cmp_mode);
int32_t luna_cmp_vs_i32i32o32(const int32_t *src1, const int32_t scalar, int32_t *dst, uint32_t size, uint32_t cmp_mode);
```

支持比较类型如下：
```
typedef enum
{
	LUNA_CMP_GREATER_THAN = 0,
	LUNA_CMP_GREATER_OR_EQUAL,
	LUNA_CMP_LESS_THAN,
	LUNA_CMP_LESS_OR_EQUAL,
	LUNA_CMP_EQUAL,
} VEC_CMP_MODE;
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 两个输入的内存类型需要保持一致，支持输入输出地址相同

#### 3.1.7.1 `luna_cmp_vv_i8i8o8`
**API声明如下**
`int32_t luna_cmp_vv_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t size, uint32_t cmp_mode);`

**功能描述**
该函数用于计算向量与向量比较。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为8bit;
- `*src2`：[in]第二个源向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `cmp_mode`：[in]比较类型，参考`VEC_CMP_MODE`;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.2 `luna_cmp_vv_i16i16o16`
**API声明如下**
`int32_t luna_cmp_vv_i16i16o16(const int16_t *src1, const int16_t *src2, int16_t *dst, uint32_t size, uint32_t cmp_mode);`

**功能描述**
该函数用于计算向量与向量比较。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为16bit;
- `*src2`：[in]第二个源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `cmp_mode`：[in]比较类型，参考`VEC_CMP_MODE`;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.3 `luna_cmp_vv_i32i32o32`
**API声明如下**
`int32_t luna_cmp_vv_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t cmp_mode);`

**功能描述**
该函数用于计算向量与向量比较。

**参数**
- `*src1`：[in]第一个源向量起始地址，元素均为32bit;
- `*src2`：[in]第二个源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `cmp_mode`：[in]比较类型，参考`VEC_CMP_MODE`;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.4 `luna_cmp_vs_i8i8o8`
**API声明如下**
`int32_t luna_cmp_vs_i8i8o8(const int8_t *src1, const int8_t scalar, int8_t *dst, uint32_t size, uint32_t cmp_mode);`

**功能描述**
该函数用于计算向量与标量比较。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为8bit;
- `scalar`：[in]标量值，8bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `cmp_mode`：[in]比较类型，参考`VEC_CMP_MODE`;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.5 `luna_cmp_vs_i16i16o16`
**API声明如下**
`int32_t luna_cmp_vs_i16i16o16(const int16_t *src1, const int16_t scalar, int16_t *dst, uint32_t size, uint32_t cmp_mode);`

**功能描述**
该函数用于计算向量与标量比较。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为16bit;
- `scalar`：[in]标量值，16bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `cmp_mode`：[in]比较类型，参考`VEC_CMP_MODE`;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.7.6 `luna_cmp_vs_i32i32o32`
**API声明如下**
`int32_t luna_cmp_vs_i32i32o32(const int32_t *src1, const int32_t scalar, int32_t *dst, uint32_t size, uint32_t cmp_mode);`

**功能描述**
该函数用于计算向量与标量比较。

**参数**
- `*src`：[in]第一个源向量起始地址，元素均为32bit;
- `scalar`：[in]标量值，32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `cmp_mode`：[in]比较类型，参考`VEC_CMP_MODE`;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.1.8 向量最大值/最小值
公式定义如下：
> $$
> [value, index] = max(A), N = length(A) \\
> [value, index] = min(A), N = length(A)
> $$

接口声明如下：
```
int32_t luna_max_i8o32(const int8_t *src, int32_t *dst, uint32_t size);
int32_t luna_min_i8o32(const int8_t *src, int32_t *dst, uint32_t size);
int32_t luna_max_i16o32(const int16_t *src, int32_t *dst, uint32_t size);
int32_t luna_min_i16o32(const int16_t *src, int32_t *dst, uint32_t size);
int32_t luna_max_i32o32(const int32_t *src, int32_t* dst, uint32_t size);
int32_t luna_min_i32o32(const int32_t *src, int32_t *dst, uint32_t size);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同，输出地址的有两个值，第一个值是最大值，第二个是最大值所在的index，从0开始计数，当一组向量中存在多个最大值时，取第一个最大值对应的index。

#### 3.1.8.1 `luna_max_i8o32`
**API声明如下**
`int32_t luna_max_i8o32(const int8_t *src, int32_t *dst, uint32_t size);`

**功能描述**
该函数用于计算向量的最大值。

**参数**
- `*src`：[in]源向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]源向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

**注意：** 输出地址的第一个32bit是最大值，第二个32bit是最大值所在的index，从0开始计数，当一组向量中存在多个最大值时，取第一个最大值对应的index。

#### 3.1.8.2 `luna_max_i16o32`
**API声明如下**
`int32_t luna_max_i16o32(const int16_t *src, int32_t *dst, uint32_t size);`

**功能描述**
该函数用于计算向量的最大值。

**参数**
- `*src`：[in]源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]源向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

**注意：** 输出地址的第一个32bit是最大值，第二个32bit是最大值所在的index，从0开始计数，当一组向量中存在多个最大值时，取第一个最大值对应的index。

#### 3.1.8.3 `luna_max_i32o32`
**API声明如下**
`int32_t luna_max_i32o32(const int32_t *src, int32_t* dst, uint32_t size);`

**功能描述**
该函数用于计算向量的最大值。

**参数**
- `*src`：[in]源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]源向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

**注意：** 输出地址的第一个32bit是最大值，第二个32bit是最大值所在的index，从0开始计数，当一组向量中存在多个最大值时，取第一个最大值对应的index。


#### 3.1.8.4 `luna_min_i8o32`
**API声明如下**
`int32_t luna_min_i8o32(const int8_t *src, int32_t *dst, uint32_t size);`

**功能描述**
该函数用于计算向量的最小值。

**参数**
- `*src`：[in]源向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]源向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

**注意：** 输出地址的第一个32bit是最小值，第二个32bit是最小值所在的index，从0开始计数，当一组向量中存在多个最小值时，取第一个最小值对应的index。


#### 3.1.8.5 `luna_min_i16o32`
**API声明如下**
`int32_t luna_min_i16o32(const int16_t *src, int32_t *dst, uint32_t size);`

**功能描述**
该函数用于计算向量的最小值。

**参数**
- `*src`：[in]源向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]源向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

**注意：** 输出地址的第一个32bit是最小值，第二个32bit是最小值所在的index，从0开始计数，当一组向量中存在多个最小值时，取第一个最小值对应的index。


#### 3.1.8.6 `luna_min_i32o32`
**API声明如下**
`int32_t luna_min_i32o32(const int32_t *src, int32_t *dst, uint32_t size);`

**功能描述**
该函数用于计算向量的最小值。

**参数**
- `*src`：[in]源向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]源向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

**注意：** 输出地址的第一个32bit是最小值，第二个32bit是最小值所在的index，从0开始计数，当一组向量中存在多个最小值时，取第一个最小值对应的index。

### 3.1.10 向量除法
公式定义如下：
> $$
> C(i) = A(i) / B(i), 0 ≤ i < length(A)
> $$

接口声明如下：
`int32_t luna_div_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);`

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="4">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移</td>
        <td>右移位数shift范围[0-29]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同

#### 3.1.10.1 `luna_div_i32i32o32`
**API声明如下**
`int32_t luna_div_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量除向量。

**参数**
- `*src1`：[in]分母向量起始地址，元素均为32bit;
- `*src2`：[in]分子向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.1.11 向量除标量
公式定义如下：
> $$
> C(i) = A(i) / scalar, 0 ≤ i < length(A)
> $$

接口声明如下：
`int32_t luna_div_scalar_i32i32o32(const int32_t *src, const int32_t scalar, int32_t *dst, uint32_t size, uint32_t shift);`

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="4">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 两个输入的内存类型需要保持一致，支持输入输出地址相同

#### 3.1.11.1 `luna_div_scalar_i32i32o32`
**API声明如下**
`int32_t luna_div_scalar_i32i32o32(const int32_t *src, const int32_t scalar, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量除标量。

**参数**
- `*src`：[in]分母向量起始地址，元素均为32bit;
- `scalar`：[in]分子标量，32bit数据;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.1.12 向量加权求和
公式定义如下：
> $$
> C(i) = A(i) * a +  B(i) * b, 0 ≤ i < length(A)
> $$

接口声明如下：
```
int32_t luna_scale_add_i8i8o8(const int8_t *src1, const int8_t scalar1, const int8_t *src2, const int8_t scalar2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_add_i8i8o16(const int8_t *src1, const int8_t scalar1, const int8_t *src2, const int8_t scalar2, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_add_i16i16o8(const int16_t *src1, const int16_t scalar1, const int16_t *src2, const int16_t scalar2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_add_i16i16o16(const int16_t *src1, const int16_t scalar1, const int16_t *src2, const int16_t scalar2, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_add_i16i16o32(const int16_t *src1, const int16_t scalar1, const int16_t *src2, const int16_t scalar2, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_add_i32i32o8(const  int32_t *src1, const int32_t scalar1, const  int32_t *src2, const int32_t scalar3, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_add_i32i32o16(const  int32_t *src1, const int32_t scalar1, const  int32_t *src2, const int32_t scalar3, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_add_i32i32o32(const  int32_t *src1, const int32_t scalar1, const  int32_t *src2, const int32_t scalar3, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_scale_add_i32i32o64(const  int32_t *src1, const int32_t scalar1, const  int32_t *src2, const int32_t scalar3, int64_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 两个输入的内存类型需要保持一致，支持输入输出地址相同

#### 3.1.12.1 `luna_scale_add_i8i8o8`
**API声明如下**
`int32_t luna_scale_add_i8i8o8(const int8_t *src1, const int8_t scalar1, const int8_t *src2, const int8_t scalar2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量再相加。

**参数**
- `*src1`：[in]分母向量起始地址，元素均为8bit;
- `scalar1`：[in]分母向量起始地址，元素均为8bit;
- `*src2`：[in]分子向量起始地址，元素均为8bit;
- `scalar2`：[in]分母向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.12.2 `luna_scale_add_i8i8o16`
**API声明如下**
`int32_t luna_scale_add_i8i8o16(const int8_t *src1, const int8_t scalar1, const int8_t *src2, const int8_t scalar2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量再相加。

**参数**
- `*src1`：[in]分母向量起始地址，元素均为8bit;
- `scalar1`：[in]分母向量起始地址，元素均为8bit;
- `*src2`：[in]分子向量起始地址，元素均为8bit;
- `scalar2`：[in]分母向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.12.3 `luna_scale_add_i16i16o8`
**API声明如下**
`int32_t luna_scale_add_i16i16o8(const int16_t *src1, const int16_t scalar1, const int16_t *src2, const int16_t scalar2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量再相加。

**参数**
- `*src1`：[in]分母向量起始地址，元素均为16bit;
- `scalar1`：[in]分母向量起始地址，元素均为16bit;
- `*src2`：[in]分子向量起始地址，元素均为16bit;
- `scalar2`：[in]分母向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.12.4 `luna_scale_add_i16i16o16`
**API声明如下**
`int32_t luna_scale_add_i16i16o16(const int16_t *src1, const int16_t scalar1, const int16_t *src2, const int16_t scalar2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量再相加。

**参数**
- `*src1`：[in]分母向量起始地址，元素均为16bit;
- `scalar1`：[in]分母向量起始地址，元素均为16bit;
- `*src2`：[in]分子向量起始地址，元素均为16bit;
- `scalar2`：[in]分母向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.12.5 `luna_scale_add_i16i16o32`
**API声明如下**
`int32_t luna_scale_add_i16i16o32(const int16_t *src1, const int16_t scalar1, const int16_t *src2, const int16_t scalar2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量再相加。

**参数**
- `*src1`：[in]分母向量起始地址，元素均为16bit;
- `scalar1`：[in]分母向量起始地址，元素均为16bit;
- `*src2`：[in]分子向量起始地址，元素均为16bit;
- `scalar2`：[in]分母向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.12.6 `luna_scale_add_i32i32o8`
**API声明如下**
`int32_t luna_scale_add_i32i32o8(const int32_t *src1, const int32_t scalar1, const int32_t *src2, const int32_t scalar2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量再相加。

**参数**
- `*src1`：[in]分母向量起始地址，元素均为32bit;
- `scalar1`：[in]分母向量起始地址，元素均为32bit;
- `*src2`：[in]分子向量起始地址，元素均为32bit;
- `scalar2`：[in]分母向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.12.7 `luna_scale_add_i32i32o16`
**API声明如下**
`int32_t luna_scale_add_i32i32o16(const int32_t *src1, const int32_t scalar1, const int32_t *src2, const int32_t scalar2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量再相加。

**参数**
- `*src1`：[in]分母向量起始地址，元素均为32bit;
- `scalar1`：[in]分母向量起始地址，元素均为32bit;
- `*src2`：[in]分子向量起始地址，元素均为32bit;
- `scalar2`：[in]分母向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.12.8 `luna_scale_add_i32i32o32`
**API声明如下**
`int32_t luna_scale_add_i32i32o32(const int32_t *src1, const int32_t scalar1, const int32_t *src2, const int32_t scalar2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量再相加。

**参数**
- `*src1`：[in]分母向量起始地址，元素均为32bit;
- `scalar1`：[in]分母向量起始地址，元素均为32bit;
- `*src2`：[in]分子向量起始地址，元素均为32bit;
- `scalar2`：[in]分母向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.1.12.9 `luna_scale_add_i32i32o64`
**API声明如下**
`int32_t luna_scale_add_i32i32o64(const int32_t *src1, const int32_t scalar1, const int32_t *src2, const int32_t scalar2, int64_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量乘标量再相加。

**参数**
- `*src1`：[in]分母向量起始地址，元素均为32bit;
- `scalar1`：[in]分母向量起始地址，元素均为32bit;
- `*src2`：[in]分子向量起始地址，元素均为32bit;
- `scalar2`：[in]分母向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为64bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.1.13 向量开方
公式定义如下：
> $$
> Y(i) = \sqrt{X(i)}, 0 ≤ i < length(A)
> $$

接口声明如下：
```
int32_t luna_sqrt_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同

#### 3.1.13.1 `luna_sqrt_i32o32`
**API声明如下**
`int32_t luna_sqrt_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量开方。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.1.14 向量开方求倒数
公式定义如下：
> $$
> Y(i) = 1/\sqrt{X(i)}, 0 ≤ i < length(A)
> $$

接口声明如下：
```
int32_t luna_sqrt_rcp_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同

#### 3.1.14.1 `luna_sqrt_rcp_i32o32`
**API声明如下**
`int32_t luna_sqrt_rcp_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算向量开方再求倒数。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


## 3.2 复向量
### 3.2.1 复向量相乘
公式定义如下：
> $$
> (a+bi)*(c+di)=(a*c-b*d)+(a*d+b*c)i
> $$

接口声明如下：
```
int32_t luna_clx_mul_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_clx_mul_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_clx_mul_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_clx_conj_mul_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_clx_mul_real_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_clx_mul_real_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_clx_mul_real_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_clx_mul_out_real_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_clx_mul_out_real_i32i32o64(const int32_t *src1, const int32_t *src2, int64_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 两个输入的内存类型需要保持一致，支持输入输出地址相同（输出数据类型小于等于输入数据类型），复数存储均为实虚交替

#### 3.2.1.1 `luna_clx_mul_i32i32o8`
**API声明如下**
`int32_t luna_clx_mul_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量相乘输出复向量。

**参数**
- `*src1`：[in]源向量1的起始地址，元素均为32bit，输入为实虚交替;
- `*src2`：[in]源向量2的起始地址，元素均为32bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为8bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.2.1.2 `luna_clx_mul_i32i32o16`
**API声明如下**
`int32_t luna_clx_mul_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量相乘输出复向量。

**参数**
- `*src1`：[in]源向量1的起始地址，元素均为32bit，输入为实虚交替;
- `*src2`：[in]源向量2的起始地址，元素均为32bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为16bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.2.1.3 `luna_clx_mul_i32i32o32`
**API声明如下**
`int32_t luna_clx_mul_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量相乘输出复向量。

**参数**
- `*src1`：[in]源向量1的起始地址，元素均为32bit，输入为实虚交替;
- `*src2`：[in]源向量2的起始地址，元素均为32bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为32bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.2.1.4 `luna_clx_conj_mul_i32i32o32`
**API声明如下**
`int32_t luna_clx_conj_mul_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量A乘以复向量B的共轭输出复向量。

**参数**
- `*src1`：[in]源向量1的起始地址，元素均为32bit，输入为实虚交替;
- `*src2`：[in]源向量2的起始地址，元素均为32bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为32bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.2.1.5 `luna_clx_mul_real_i32i32o8`
**API声明如下**
`int32_t luna_clx_mul_real_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量A乘以实数B输出复向量。

**参数**
- `*src1`：[in]源向量1的起始地址，元素均为32bit，输入为实虚交替;
- `*src2`：[in]源向量2的起始地址，元素均为32bit，输入为实数;
- `*dst`：[out]输出向量起始地址，元素均为8bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.2.1.6 `luna_clx_mul_real_i32i32o16`
**API声明如下**
`int32_t luna_clx_mul_real_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量A乘以实数B输出复向量。

**参数**
- `*src1`：[in]源向量1的起始地址，元素均为32bit，输入为实虚交替;
- `*src2`：[in]源向量2的起始地址，元素均为32bit，输入为实数;
- `*dst`：[out]输出向量起始地址，元素均为16bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.2.1.7 `luna_clx_mul_real_i32i32o32`
**API声明如下**
`int32_t luna_clx_mul_real_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量A乘以实数B输出复向量。

**参数**
- `*src1`：[in]源向量1的起始地址，元素均为32bit，输入为实虚交替;
- `*src2`：[in]源向量2的起始地址，元素均为32bit，输入为实数;
- `*dst`：[out]输出向量起始地址，元素均为32bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.2.1.8 `luna_clx_mul_out_real_i32i32o32`
**API声明如下**
`int32_t luna_clx_mul_out_real_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量相乘输出实部。

**参数**
- `*src1`：[in]源向量1的起始地址，元素均为32bit，输入为实虚交替;
- `*src2`：[in]源向量2的起始地址，元素均为32bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为32bit，输出为实数;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.2.1.9 `luna_clx_mul_out_real_i32i32o64`
**API声明如下**
`int32_t luna_clx_mul_out_real_i32i32o64(const int32_t *src1, const int32_t *src2, int64_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量相乘输出实部。

**参数**
- `*src1`：[in]源向量1的起始地址，元素均为32bit，输入为实虚交替;
- `*src2`：[in]源向量2的起始地址，元素均为32bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为64bit，输出为实数;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.2.2 复向量求共轭
公式定义如下：
> $$
> z = (a + bi) \\
> overline(z) = (a - bi)
> $$

接口声明如下：
```
int32_t luna_conjugate_i8o8(const int8_t *src, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_conjugate_i8o16(const int8_t *src, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_conjugate_i16o8(const int16_t *src, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_conjugate_i16o16(const int16_t *src, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_conjugate_i16o32(const int16_t *src, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_conjugate_i32o8(const int32_t *src, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_conjugate_i32o16(const int32_t *src, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_conjugate_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_conjugate_i32o64(const int32_t *src, int64_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同


#### 3.2.2.1 `luna_conjugate_i8o8`
**API声明如下**
`int32_t luna_conjugate_i8o8(const int8_t *src, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量共轭。

**参数**
- `*src`：[in]源向量的起始地址，元素均为8bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为8bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.2.2.2 `luna_conjugate_i8o16`
**API声明如下**
`int32_t luna_conjugate_i8o16(const int8_t *src, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量共轭。

**参数**
- `*src`：[in]源向量的起始地址，元素均为8bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为16bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.2.2.3 `luna_conjugate_i16o8`
**API声明如下**
`int32_t luna_conjugate_i16o8(const int16_t *src, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量共轭。

**参数**
- `*src`：[in]源向量的起始地址，元素均为16bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为8bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.2.2.4 `luna_conjugate_i16o16`
**API声明如下**
`int32_t luna_conjugate_i16o16(const int16_t *src, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量共轭。

**参数**
- `*src`：[in]源向量的起始地址，元素均为16bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为16bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.2.2.5 `luna_conjugate_i16o32`
**API声明如下**
`int32_t luna_conjugate_i16o32(const int16_t *src, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量共轭。

**参数**
- `*src`：[in]源向量的起始地址，元素均为16bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为32bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.2.2.6 `luna_conjugate_i32o8`
**API声明如下**
`int32_t luna_conjugate_i32o8(const int32_t *src, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量共轭。

**参数**
- `*src`：[in]源向量的起始地址，元素均为32bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为8bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.2.2.7 `luna_conjugate_i32o16`
**API声明如下**
`int32_t luna_conjugate_i32o16(const int32_t *src, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量共轭。

**参数**
- `*src`：[in]源向量的起始地址，元素均为32bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为16bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.2.2.8 `luna_conjugate_i32o32`
**API声明如下**
`int32_t luna_conjugate_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量共轭。

**参数**
- `*src`：[in]源向量的起始地址，元素均为32bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为32bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.2.2.9 `luna_conjugate_i32o64`
**API声明如下**
`int32_t luna_conjugate_i32o64(const int32_t *src, int64_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量共轭。

**参数**
- `*src`：[in]源向量的起始地址，元素均为32bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为64bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.2.3 复向量求能量
公式定义如下：
> $$
> z = (a + bi) \\
> power(z) = a * a + b * b
> $$

接口声明如下：
```
int32_t luna_power_spectrum_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_power_spectrum_i32o64(const int32_t *src, int64_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>移位</td>
        <td>只支持右移</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同，复数存储均为实虚交替


#### 3.2.3.1 `luna_power_spectrum_i32o32`
**API声明如下**
`int32_t luna_power_spectrum_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量能量。

**参数**
- `*src`：[in]源向量的起始地址，元素均为32bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为32bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.2.3.2 `luna_power_spectrum_i32o64`
**API声明如下**
`int32_t luna_power_spectrum_i32o64(const int32_t *src, int64_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算复向量能量。

**参数**
- `*src`：[in]源向量的起始地址，元素均为32bit，输入为实虚交替;
- `*dst`：[out]输出向量起始地址，元素均为64bit，输出为实虚交替;
- `size`：[in]源向量的长度，即元素个数;
- `shift`：[in]输出向量右移位数，默认方式为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


## 3.3 矩阵

### 3.3.1 普通矩阵乘法

示意图如下：

![图片](./imgs/mat_mul.jpg)

上图为普通矩阵乘示意图，上图中左矩阵A大小为（M,N）,右矩阵B大小为（N，L），输出矩阵C大小为（M，L）。矩阵A，B必须满足矩阵大小限制。

接口声明如下：
```
int32_t luna_mat_mul_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_mat_mul_i8i8o16(const int8_t *src1, const int8_t *src2, int16_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_mat_mul_i8i8o32(const int8_t *src1, const int8_t *src2, int32_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_mat_mul_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_mat_mul_i16i16o16(const int16_t *src1, const int16_t *src2, int16_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_mat_mul_i16i16o32(const int16_t *src1, const int16_t *src2, int32_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_mat_mul_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_mat_mul_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_mat_mul_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">左输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>64K(Bytes)</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td rowspan="3">右输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>64K(Bytes)</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td rowspan="3">输出矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>右移位</td>
        <td>右移位</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

矩阵乘法大小限制详细说明，如下表，ceil()表示向上取整，M、N、L分别为左矩阵行数、列数以及右矩阵列数：(下述大小表示的是矩阵元素的个数)

<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">矩阵数据类型</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">左矩阵限制</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">右矩阵限制</th>
    </tr>
    <tr>
        <td>8bit矩阵乘法</td>
        <td>(ceil(M/4)*4)*(ceil(N/8)*8) <= 64K(Pixels)</td>
        <td>(ceil(N/8)*8)*(ceil(L/8)*8) <= 64K(Pixels)</td>
    </tr>
    <tr>
        <td>16bit矩阵乘法</td>
        <td>(ceil(M/4)*4)*(ceil(N/8)*8) <= 32K(Pixels)</td>
        <td>(ceil(N/8)*8)*(ceil(L/8)*8) <= 32K(Pixels)</td>
    </tr>
    <tr>
        <td>32bit矩阵乘法</td>
        <td>(ceil(M/4)*4)*(ceil(N/8)*8) <= 16K(Pixels)</td>
        <td>(ceil(N/8)*8)*(ceil(L/8)*8) <= 16K(Pixels)</td>
    </tr>
</table>

**注意：** 
* 支持输入输出地址相同。

#### 3.3.1.1 `luna_mat_mul_i8i8o8`
**API声明如下**
`int32_t luna_mat_mul_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.1.2 `luna_mat_mul_i8i8o16`
**API声明如下**
`int32_t luna_mat_mul_i8i8o16(const int8_t *src1, const int8_t *src2, int16_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.1.3 `luna_mat_mul_i8i8o32`
**API声明如下**
`int32_t luna_mat_mul_i8i8o32(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.1.4 `luna_mat_mul_i16i16o8`
**API声明如下**
`int32_t luna_mat_mul_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.1.5 `luna_mat_mul_i16i16o16`
**API声明如下**
`int32_t luna_mat_mul_i16i16o16(const int16_t *src1, const int16_t *src2, int16_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.1.6 `luna_mat_mul_i16i16o32`
**API声明如下**
`int32_t luna_mat_mul_i16i16o32(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.1.7 `luna_mat_mul_i32i32o8`
**API声明如下**
`int32_t luna_mat_mul_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.1.8 `luna_mat_mul_i32i32o16`
**API声明如下**
`int32_t luna_mat_mul_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.1.9 `luna_mat_mul_i32i32o32`
**API声明如下**
`int32_t luna_mat_mul_i8i8o32(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.3.2 分块矩阵乘法

示意图如下：

![图片](./imgs/mat_mul_inv.jpg)

上图为分块矩阵乘法示意图，图中拆分数2块，左矩阵A大小为（M,N），读取行间隔为i_inv1；右矩阵B大小为（N，L），读取行间隔为i_inv2；输出矩阵C大小为（M，L），写入行间隔为o_inv。分块矩阵A(0,0)、B(0,0)必须满足普通矩阵的大小限制。

接口声明如下：
```
int32_t luna_mat_mul_inv_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);
int32_t luna_mat_mul_inv_i8i8o16(const int8_t *src1, const int8_t *src2, int16_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);
int32_t luna_mat_mul_inv_i8i8o32(const int8_t *src1, const int8_t *src2, int32_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);
int32_t luna_mat_mul_inv_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);
int32_t luna_mat_mul_inv_i16i16o16(const int16_t *src1, const int16_t *src2, int16_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);
int32_t luna_mat_mul_inv_i16i16o32(const int16_t *src1, const int16_t *src2, int32_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);
int32_t luna_mat_mul_inv_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);
int32_t luna_mat_mul_inv_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);
int32_t luna_mat_mul_inv_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="4">左输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>64K(Bytes)</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td>左矩阵列数</td>
        <td>小于等于左矩阵行间隔</td>
    </tr>
    <tr>
        <td rowspan="4">右输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>64K(Bytes)</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td>右矩阵列数</td>
        <td>小于等于右矩阵行间隔</td>
    </tr>
    <tr>
        <td rowspan="4">输出矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>输出矩阵列数</td>
        <td>小于等于输出矩阵行间隔</td>
    </tr>
    <tr>
        <td>右移位</td>
        <td>右移位</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

矩阵乘法大小限制详细说明，如下表，ceil()表示向上取整，M、N、L分别为左矩阵行数、列数以及右矩阵列数：(下述大小表示的是矩阵元素的个数)

<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">矩阵数据类型</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">左矩阵限制</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">右矩阵限制</th>
    </tr>
    <tr>
        <td>8bit矩阵乘法</td>
        <td>(ceil(M/4)*4)*(ceil(N/8)*8) <= 64K(Pixels)</td>
        <td>(ceil(N/8)*8)*(ceil(L/8)*8) <= 64K(Pixels)</td>
    </tr>
    <tr>
        <td>16bit矩阵乘法</td>
        <td>(ceil(M/4)*4)*(ceil(N/8)*8) <= 32K(Pixels)</td>
        <td>(ceil(N/8)*8)*(ceil(L/8)*8) <= 32K(Pixels)</td>
    </tr>
    <tr>
        <td>32bit矩阵乘法</td>
        <td>(ceil(M/4)*4)*(ceil(N/8)*8) <= 16K(Pixels)</td>
        <td>(ceil(N/8)*8)*(ceil(L/8)*8) <= 16K(Pixels)</td>
    </tr>
</table>

**注意：** 
* 不支持输入输出地址相同。


#### 3.3.2.1 `luna_mat_mul_inv_i8i8o8`
**API声明如下**
`int32_t luna_mat_mul_inv_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `i_inv1`：[in]左矩阵的行间隔大小;
- `i_inv2`：[in]右矩阵的行间隔大小;
- `o_inv`：[in]输出矩阵的行间隔大小;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.2.2 `luna_mat_mul_inv_i8i8o16`
**API声明如下**
`int32_t luna_mat_mul_inv_i8i8o8(const int8_t *src1, const int8_t *src2, int16_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `i_inv1`：[in]左矩阵的行间隔大小;
- `i_inv2`：[in]右矩阵的行间隔大小;
- `o_inv`：[in]输出矩阵的行间隔大小;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.2.3 `luna_mat_mul_inv_i8i8o32`
**API声明如下**
`int32_t luna_mat_mul_inv_i8i8o32(const int8_t *src1, const int8_t *src2, int32_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `i_inv1`：[in]左矩阵的行间隔大小;
- `i_inv2`：[in]右矩阵的行间隔大小;
- `o_inv`：[in]输出矩阵的行间隔大小;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.2.4 `luna_mat_mul_inv_i16i16o8`
**API声明如下**
`int32_t luna_mat_mul_inv_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `i_inv1`：[in]左矩阵的行间隔大小;
- `i_inv2`：[in]右矩阵的行间隔大小;
- `o_inv`：[in]输出矩阵的行间隔大小;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.2.5 `luna_mat_mul_inv_i16i16o16`
**API声明如下**
`int32_t luna_mat_mul_inv_i16i16o8(const int16_t *src1, const int16_t *src2, int16_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `i_inv1`：[in]左矩阵的行间隔大小;
- `i_inv2`：[in]右矩阵的行间隔大小;
- `o_inv`：[in]输出矩阵的行间隔大小;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.2.6 `luna_mat_mul_inv_i16i16o32`
**API声明如下**
`int32_t luna_mat_mul_inv_i16i16o32(const int16_t *src1, const int16_t *src2, int32_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `i_inv1`：[in]左矩阵的行间隔大小;
- `i_inv2`：[in]右矩阵的行间隔大小;
- `o_inv`：[in]输出矩阵的行间隔大小;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.2.7 `luna_mat_mul_inv_i32i32o8`
**API声明如下**
`int32_t luna_mat_mul_inv_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `i_inv1`：[in]左矩阵的行间隔大小;
- `i_inv2`：[in]右矩阵的行间隔大小;
- `o_inv`：[in]输出矩阵的行间隔大小;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.2.8 `luna_mat_mul_inv_i32i32o16`
**API声明如下**
`int32_t luna_mat_mul_inv_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `i_inv1`：[in]左矩阵的行间隔大小;
- `i_inv2`：[in]右矩阵的行间隔大小;
- `o_inv`：[in]输出矩阵的行间隔大小;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.2.9 `luna_mat_mul_inv_i32i32o32`
**API声明如下**
`int32_t luna_mat_mul_inv_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t row, uint32_t col, uint32_t col2, uint32_t i_inv1, uint32_t i_inv2, uint32_t o_inv, uint32_t shift);`

**功能描述**
该函数用于计算两个矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `i_inv1`：[in]左矩阵的行间隔大小;
- `i_inv2`：[in]右矩阵的行间隔大小;
- `o_inv`：[in]输出矩阵的行间隔大小;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

### 3.3.3 拆分矩阵乘法

示意图如下：

![图片](./imgs/mat_mul_split.jpg)

上图中拆分矩阵乘法示意图，图中左矩阵A大小为（M,N），按行拆分2块；右矩阵B大小为（N，L），按列拆分2块；输出矩阵C大小为（M，L），包括四块。拆分后的子矩阵A(0)、B(0)必须满足普通矩阵的大小限制。

该算子支持自动拆分，计算内部会根据矩阵大小限制和规则自动做拆分（推荐）。

接口声明如下：
```
int32_t luna_split_mat_mul_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_i8i8o16(const int8_t *src1, const int8_t *src2, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_i8i8o32(const int8_t *src1, const int8_t *src2, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_i16i16o16(const int16_t *src1, const int16_t *src2, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_i16i16o32(const int16_t *src1, const int16_t *src2, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">左输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td rowspan="3">右输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td rowspan="2">输出矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>右移位</td>
        <td>右移位</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

**注意：** 
* 不支持输入输出地址相同。

#### 3.3.3.1 `luna_split_mat_mul_i8i8o8`
**API声明如下**
`int32_t luna_split_mat_mul_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个拆分矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.3.2 `luna_split_mat_mul_i8i8o16`
**API声明如下**
`int32_t luna_split_mat_mul_i8i8o16(const int8_t *src1, const int8_t *src2, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个拆分矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.3.3 `luna_split_mat_mul_i8i8o32`
**API声明如下**
`int32_t luna_split_mat_mul_i8i8o32(const int8_t *src1, const int8_t *src2, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个拆分矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.3.4 `luna_split_mat_mul_i16i16o8`
**API声明如下**
`int32_t luna_split_mat_mul_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个拆分矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.3.5 `luna_split_mat_mul_i16i16o16`
**API声明如下**
`int32_t luna_split_mat_mul_i16i16o16(const int16_t *src1, const int16_t *src2, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个拆分矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.3.6 `luna_split_mat_mul_i16i16o32`
**API声明如下**
`int32_t luna_split_mat_mul_i16i16o32(const int16_t *src1, const int16_t *src2, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个拆分矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.3.7 `luna_split_mat_mul_i32i32o8`
**API声明如下**
`int32_t luna_split_mat_mul_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个拆分矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.3.8 `luna_split_mat_mul_i32i32o16`
**API声明如下**
`int32_t luna_split_mat_mul_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个拆分矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.3.9 `luna_split_mat_mul_i32i32o32`
**API声明如下**
`int32_t luna_split_mat_mul_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个拆分矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.3.3 分组矩阵乘法

示意图如下：

![图片](./imgs/mat_mul_group.jpg)

上图为分组矩阵乘法，图中分组数group为3，左矩阵A大小为（M, N * 3），分3组；右矩阵B大小为（N * 3，L），分3组；输出矩阵C大小为（M，L * 3），分3组。分块子矩阵A(0)、B(0)必须满足普通矩阵的大小限制。

接口声明如下：
```
int32_t luna_group_mat_mul_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_group_mat_mul_i8i8o16(const int8_t *src1, const int8_t *src2, int16_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_group_mat_mul_i8i8o32(const int8_t *src1, const int8_t *src2, int32_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_group_mat_mul_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_group_mat_mul_i16i16o16(const int16_t *src1, const int16_t *src2, int16_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_group_mat_mul_i16i16o32(const int16_t *src1, const int16_t *src2, int32_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_group_mat_mul_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_group_mat_mul_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_group_mat_mul_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">每组左输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>64K(Bytes)</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td rowspan="3">每组右输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>64(Bytes)</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td rowspan="3">输出矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>右移位</td>
        <td>右移位</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>

矩阵乘法大小限制详细说明，如下表，ceil()表示向上取整，M、N、L分别为左矩阵行数、列数以及右矩阵列数：(下述大小表示的是矩阵元素的个数)

<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">矩阵数据类型</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">左矩阵限制</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">右矩阵限制</th>
    </tr>
    <tr>
        <td>8bit矩阵乘法</td>
        <td>(ceil(M/4)*4)*(ceil(N/8)*8) <= 64K(Pixels)</td>
        <td>(ceil(N/8)*8)*(ceil(L/8)*8) <= 64K(Pixels)</td>
    </tr>
    <tr>
        <td>16bit矩阵乘法</td>
        <td>(ceil(M/4)*4)*(ceil(N/8)*8) <= 32K(Pixels)</td>
        <td>(ceil(N/8)*8)*(ceil(L/8)*8) <= 32K<(Pixels)/td>
    </tr>
    <tr>
        <td>32bit矩阵乘法</td>
        <td>(ceil(M/4)*4)*(ceil(N/8)*8) <= 16K(Pixels)</td>
        <td>(ceil(N/8)*8)*(ceil(L/8)*8) <= 16K(Pixels)</td>
    </tr>
</table>

**注意：** 
* 不支持输入输出地址相同。

#### 3.3.3.1 `luna_group_mat_mul_i8i8o8`
**API声明如下**
`int32_t luna_group_mat_mul_i8i8o8(const int8_t *src1, const int8_t *src2, int8_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `group_num`：[in]矩阵的分组数;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.3.2 `luna_group_mat_mul_i8i8o16`
**API声明如下**
`int32_t luna_group_mat_mul_i8i8o16(const int8_t *src1, const int8_t *src2, int16_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `group_num`：[in]矩阵的分组数;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.3.3 `luna_group_mat_mul_i8i8o32`
**API声明如下**
`int32_t luna_group_mat_mul_i8i8o32(const int8_t *src1, const int8_t *src2, int32_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `group_num`：[in]矩阵的分组数;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.3.4 `luna_group_mat_mul_i16i16o8`
**API声明如下**
`int32_t luna_group_mat_mul_i16i16o8(const int16_t *src1, const int16_t *src2, int8_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `group_num`：[in]矩阵的分组数;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.3.5 `luna_group_mat_mul_i16i16o16`
**API声明如下**
`int32_t luna_group_mat_mul_i16i16o16(const int16_t *src1, const int16_t *src2, int16_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `group_num`：[in]矩阵的分组数;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.3.6 `luna_group_mat_mul_i16i16o32`
**API声明如下**
`int32_t luna_group_mat_mul_i16i16o32(const int16_t *src1, const int16_t *src2, int32_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `group_num`：[in]矩阵的分组数;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.3.7 `luna_group_mat_mul_i32i32o8`
**API声明如下**
`int32_t luna_group_mat_mul_i32i32o8(const int32_t *src1, const int32_t *src2, int8_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `group_num`：[in]矩阵的分组数;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.3.8 `luna_group_mat_mul_i32i32o16`
**API声明如下**
`int32_t luna_group_mat_mul_i32i32o16(const int32_t *src1, const int32_t *src2, int16_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `group_num`：[in]矩阵的分组数;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.3.9 `luna_group_mat_mul_i32i32o32`
**API声明如下**
`int32_t luna_group_mat_mul_i32i32o32(const int32_t *src1, const int32_t *src2, int32_t *dst, uint32_t group_num, uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `group_num`：[in]矩阵的分组数;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.3.4 拆分矩阵乘法+Bias

示意图如下：

![图片](./imgs/mat_mul_split_bias.jpg)

上图拆分矩阵乘法+Bias，图中拆分数为2，左矩阵A大小为（M,N），按行拆分2块。右矩阵B大小为（N，L），按列拆分2块。Bias向量大小为（M），拆分2个向量。输出矩阵C大小为（M，L），包括四块。分块子矩阵A(0)、B(0)必须满足普通矩阵的大小限制。

该算子支持自动拆分，内部会根据矩阵大小限制和规则自动做拆分（推荐）。

该算子支持不带bias计算（bias设置为0）。

该算子的bias计算支持16bit/32bit的bias，16bit支持输出按照行向量/列向量与bias标量相加，32bit只支持输出按照行向量与bias标量相加。为了保证接口不变，通过shift参数来配置，配置如下：
```
shift bits[31]：表示是否为16bit bias输入，0表示32bit，1表示16bit，默认为32bit；
shift bits[30]：表示是否为按列相加的bias，0表示按行相加，1表示按列相加, 默认为按行相加；
```

接口声明如下：
```
int32_t luna_split_mat_mul_bias_i8i8i32o8(const int8_t *src1, const int8_t *src2, const int32_t *bias, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i8i8i32o16(const int8_t *src1, const int8_t *src2, const int32_t *bias, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i8i8i32o32(const int8_t *src1, const int8_t *src2, const int32_t *bias, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i16i16i32o8(const int16_t *src1, const int16_t *src2, const int32_t *bias, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i16i16i32o16(const int16_t *src1, const int16_t *src2, const int32_t *bias, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i16i16i32o32(const int16_t *src1, const int16_t *src2, const int32_t *bias, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i32i32i32o8(const int32_t *src1, const int32_t *src2, const int32_t *bias, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i32i32i32o16(const int32_t *src1, const int32_t *src2, const int32_t *bias, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i32i32i32o32(const int32_t *src1, const int32_t *src2, const int32_t *bias, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);

int32_t luna_split_mat_mul_bias_i4i8i32o8(const int8_t *src1, const int8_t *src2, const int32_t *bias, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i4i8i32o16(const int8_t *src1, const int8_t *src2, const int32_t *bias, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i4i8i32o32(const int8_t *src1, const int8_t *src2, const int32_t *bias, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i8i4i32o8(const int8_t *src1, const int8_t *src2, const int32_t *bias, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i8i4i32o16(const int8_t *src1, const int8_t *src2, const int32_t *bias, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
int32_t luna_split_mat_mul_bias_i8i4i32o32(const int8_t *src1, const int8_t *src2, const int32_t *bias, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">左输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td rowspan="3">右输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td rowspan="3">Bias向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td rowspan="2">输出矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>右移位</td>
        <td>右移位</td>
        <td>右移参数shift范围[0-63]，取整支持floor和floor+0.5两种方式，默认为floor+0.5</td>
    </tr>
</table>


**注意：** 
* 不支持输入输出地址相同。
* 4bit拆分后行大小必须2的倍数。

#### 3.3.4.1 `luna_split_mat_mul_bias_i8i8i32o8`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i8i8i32o8(const int8_t *src1, const int8_t *src2, const int32_t *bias, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.4.2 `luna_split_mat_mul_bias_i8i8i32o16`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i8i8i32o16(const int8_t *src1, const int8_t *src2, const int32_t *bias, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.4.3 `luna_split_mat_mul_bias_i8i8i32o32`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i8i8i32o32(const int8_t *src1, const int8_t *src2, const int32_t *bias, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.4.4 `luna_split_mat_mul_bias_i16i16i32o8`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i16i16i32o8(const int16_t *src1, const int16_t *src2, const int32_t *bias, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.4.5 `luna_split_mat_mul_bias_i16i16i32o16`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i16i16i32o16(const int16_t *src1, const int16_t *src2, const int32_t *bias, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.4.6 `luna_split_mat_mul_bias_i16i16i32o32`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i16i16i32o32(const int16_t *src1, const int16_t *src2, const int32_t *bias, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为16bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为16bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;



#### 3.3.4.7 `luna_split_mat_mul_bias_i32i32i32o8`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i32i32i32o8(const int32_t *src1, const int32_t *src2, const int32_t *bias, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.4.8 `luna_split_mat_mul_bias_i32i32i32o16`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i32i32i32o16(const int32_t *src1, const int32_t *src2, const int32_t *bias, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;



#### 3.3.4.9 `luna_split_mat_mul_bias_i32i32i32o32`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i32i32i32o32(const int32_t *src1, const int32_t *src2, const int32_t *bias, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为32bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.4.10 `luna_split_mat_mul_bias_i4i8i32o8`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i4i8i32o8(const int8_t *src1, const int8_t *src2, const int32_t *bias, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为4bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.4.11 `luna_split_mat_mul_bias_i4i8i32o16`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i4i8i32o16(const int8_t *src1, const int8_t *src2, const int32_t *bias, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为4bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.4.12 `luna_split_mat_mul_bias_i4i8i32o32`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i4i8i32o32(const int8_t *src1, const int8_t *src2, const int32_t *bias, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为4bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为8bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.3.4.13 `luna_split_mat_mul_bias_i8i4i32o8`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i8i4i32o8(const int8_t *src1, const int8_t *src2, const int32_t *bias, int8_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为4bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为8bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.4.14 `luna_split_mat_mul_bias_i8i4i32o16`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i8i4i32o16(const int8_t *src1, const int8_t *src2, const int32_t *bias, int16_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为4bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为16bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.4.15 `luna_split_mat_mul_bias_i8i4i32o32`
**API声明如下**
`int32_t luna_split_mat_mul_bias_i8i4i32o32(const int8_t *src1, const int8_t *src2, const int32_t *bias, int32_t *dst,  uint32_t row, uint32_t col, uint32_t col2, uint32_t shift);`

**功能描述**
该函数用于计算两个分组矩阵的乘法和加Bias。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为8bit;
- `*src2`：[in]右矩阵量的起始地址，元素均为4bit;
- `*bias`：[in]Bias向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `col2`：[in]右矩阵的列数;
- `shift`：[in]输出向量右移位数，默认为(floor + 0.5);

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.3.5 普通矩阵转置

示意图如下：

![图片](./imgs/mat_trans.jpg)

上图为普通矩阵乘法示意图，图中输入矩阵A的大小为（M，N），输出矩阵A^T的大小为（N，M）。

接口声明如下：
```
int32_t luna_mat_trans_i8o8(const int8_t *src1, int8_t *dst, uint32_t row, uint32_t col);
int32_t luna_mat_trans_i16o16(const int16_t *src1, int16_t *dst, uint32_t row, uint32_t col);
int32_t luna_mat_trans_i32o32(const int32_t *src1, int32_t *dst, uint32_t row, uint32_t col);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>128K(Bytes)</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">输出矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

矩阵转置大小限制详细说明，如下表，ceil()表示向上取整，M、N分别为输入矩阵行数、列数：(下述大小表示的是矩阵元素的个数)

<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">矩阵数据类型</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">矩阵限制</th>
    </tr>
    <tr>
        <td>8bit矩阵转置</td>
        <td>(ceil(M/4)*4)*(ceil(N/8)*8) <= 64K(Pixels)</td>
    </tr>
    <tr>
        <td>16bit矩阵转置</td>
        <td>(ceil(M/4)*4)*(ceil(N/4)*4) <= 64K(Pixels)</td>
    </tr>
    <tr>
        <td>32bit矩阵转置</td>
        <td>(ceil(M/2)*2)*(ceil(N/4)*4) <= 32K(Pixels)</td>
    </tr>
</table>

**注意：** 
* 支持输入输出地址相同。

#### 3.3.5.1 `luna_mat_trans_i8o8`
**API声明如下**
`int32_t luna_mat_trans_i8o8(const int8_t *src1, int8_t *dst, uint32_t row, uint32_t col);`

**功能描述**
该函数用于计算矩阵的转置。

**参数**
- `*src1`：[in]输入矩阵的起始地址，元素均为8bit;
- `*dst`：[out]输出矩阵的起始地址，元素均为8bit;
- `row`：[in]输入矩阵的行数;
- `col`：[in]输出矩阵的列数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.5.2 `luna_mat_trans_i16o16`
**API声明如下**
`int32_t luna_mat_trans_i16o16(const int16_t *src1, int16_t *dst, uint32_t row, uint32_t col);`

**功能描述**
该函数用于计算矩阵的转置。

**参数**
- `*src1`：[in]输入矩阵的起始地址，元素均为16bit;
- `*dst`：[out]输出矩阵的起始地址，元素均为16bit;
- `row`：[in]输入矩阵的行数;
- `col`：[in]输出矩阵的列数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.5.3 `luna_mat_trans_i32o32`
**API声明如下**
`int32_t luna_mat_trans_i32o32(const int32_t *src1, int32_t *dst, uint32_t row, uint32_t col);`

**功能描述**
该函数用于计算矩阵的转置。

**参数**
- `*src1`：[in]输入矩阵的起始地址，元素均为32bit;
- `*dst`：[out]输出矩阵的起始地址，元素均为32bit;
- `row`：[in]输入矩阵的行数;
- `col`：[in]输入矩阵的列数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.3.6 分块矩阵转置（推荐）

示意图如下：

![图片](./imgs/mat_trans_inv.jpg)

上图为分块矩阵转置示意图，图中输入矩阵A(0,0)的大小为（M，N），输入矩阵行间距为i_inv;输出矩阵A(0,0)^T的大小为（N，M），输出矩阵行间距为o_inv。

接口声明如下：
```
int32_t luna_mat_trans_inv_i8o8(const int8_t *src, int8_t *dst, uint32_t row, uint32_t col, uint32_t i_inv, uint32_t o_inv);
int32_t luna_mat_trans_inv_i16o16(const int16_t *src, int16_t *dst, uint32_t row, uint32_t col, uint32_t i_inv, uint32_t o_inv);
int32_t luna_mat_trans_inv_i32o32(const int32_t *src, int32_t *dst, uint32_t row, uint32_t col, uint32_t i_inv, uint32_t o_inv);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>128K(Bytes)</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">输出矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

矩阵转置大小限制详细说明，如下表，ceil()表示向上取整，M、N分别为输入矩阵行数、列数：(下述大小表示的是矩阵元素的个数)

<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">矩阵数据类型</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">矩阵限制</th>
    </tr>
    <tr>
        <td>8bit矩阵转置</td>
        <td>(ceil(M/4)*4)*(ceil(N/8)*8) <= 64K(Pixels)</td>
    </tr>
    <tr>
        <td>16bit矩阵转置</td>
        <td>(ceil(M/4)*4)*(ceil(N/4)*4) <= 64K(Pixels)</td>
    </tr>
    <tr>
        <td>32bit矩阵转置</td>
        <td>(ceil(M/2)*2)*(ceil(N/4)*4) <= 32K(Pixels)</td>
    </tr>
</table>

**注意：** 
* 不支持输入输出地址相同。

#### 3.3.6.1 `luna_mat_trans_inv_i8o8`
**API声明如下**
`int32_t luna_mat_trans_inv_i8o8(const int8_t *src, int8_t *dst, uint32_t row, uint32_t col, uint32_t i_inv, uint32_t o_inv);`

**功能描述**
该函数用于计算分块矩阵的转置。

**参数**
- `*src1`：[in]输入矩阵的起始地址，元素均为8bit;
- `*dst`：[out]输出矩阵的起始地址，元素均为8bit;
- `row`：[in]输入矩阵的行数;
- `col`：[in]输入矩阵的列数;
- `i_inv`：[in]输入矩阵的相邻两行首元素的间隔点数;
- `o_inv`：[in]输出矩阵的相邻两行首元素的间隔点数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.6.2 `luna_mat_trans_inv_i16o16`
**API声明如下**
`int32_t luna_mat_trans_inv_i16o16(const int16_t *src, int16_t *dst, uint32_t row, uint32_t col, uint32_t i_inv, uint32_t o_inv);`

**功能描述**
该函数用于计算分块矩阵的转置。

**参数**
- `*src1`：[in]输入矩阵的起始地址，元素均为16bit;
- `*dst`：[out]输出矩阵的起始地址，元素均为16bit;
- `row`：[in]输入矩阵的行数;
- `col`：[in]输入矩阵的列数;
- `i_inv`：[in]输入矩阵的相邻两行首元素的间隔点数;
- `o_inv`：[in]输出矩阵的相邻两行首元素的间隔点数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.6.3 `luna_mat_trans_inv_i32o32`
**API声明如下**
`int32_t luna_mat_trans_inv_i32o32(const int32_t *src, int32_t *dst, uint32_t row, uint32_t col, uint32_t i_inv, uint32_t o_inv);`

**功能描述**
该函数用于计算分块矩阵的转置。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;
- `i_inv`：[in]输入矩阵的相邻两行首元素的间隔点数;
- `o_inv`：[in]输出矩阵的相邻两行首元素的间隔点数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.3.7 拆分矩阵转置（推荐）

示意图如下：

![图片](./imgs/mat_trans_split.jpg)

上图为拆分矩阵转置示意图，图中拆分数为2，输入矩阵A(0)的大小为（M，N），输入矩阵按照行拆分2块；输出矩阵A(0)^T的大小为（N，M），输出矩阵拆分为2块。

该算子支持自动拆分，计算内部根据矩阵大小限制和拆分规则做拆分（推荐）。

接口声明如下：
```
int32_t luna_split_mat_trans_i8o8(const int8_t *src, int8_t *dst, uint32_t row, uint32_t col);
int32_t luna_split_mat_trans_i16o16(const int16_t *src, int16_t *dst, uint32_t row, uint32_t col);
int32_t luna_split_mat_trans_i32o32(const int32_t *src, int32_t *dst, uint32_t row, uint32_t col);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">输出矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 
* 不支持输入输出地址相同。

#### 3.3.6.1 `luna_split_mat_trans_i8o8`
**API声明如下**
`int32_t luna_split_mat_trans_i8o8(const int8_t *src, int8_t *dst, uint32_t row, uint32_t col);`

**功能描述**
该函数用于计算分块矩阵的转置。

**参数**
- `*src1`：[in]输入矩阵的起始地址，元素均为8bit;
- `*dst`：[out]输出矩阵的起始地址，元素均为8bit;
- `row`：[in]输入矩阵的行数;
- `col`：[in]输入矩阵的列数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.6.3 `luna_split_mat_trans_i16o16`
**API声明如下**
`int32_t luna_split_mat_trans_i16o16(const int16_t *src, int16_t *dst, uint32_t row, uint32_t col);`

**功能描述**
该函数用于计算分块矩阵的转置。

**参数**
- `*src1`：[in]输入矩阵的起始地址，元素均为16bit;
- `*dst`：[out]输出矩阵的起始地址，元素均为16bit;
- `row`：[in]输入矩阵的行数;
- `col`：[in]输入矩阵的列数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.6.2 `luna_split_mat_trans_i32o32`
**API声明如下**
`int32_t luna_split_mat_trans_i32o32(const int32_t *src, int32_t *dst, uint32_t row, uint32_t col);`

**功能描述**
该函数用于计算分块矩阵的转置。

**参数**
- `*src1`：[in]左矩阵的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `row`：[in]左矩阵的行数;
- `col`：[in]左矩阵的列数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.3.8 三维矩阵转置

示意图如下：

![图片](./imgs/mat_trans_3d.jpg)

上图为三维转置示意图，图中原始维度排布为(0,1,2)，支持5种输出维度排布，分别为（0，2，1），（2，0，1），（2，1，0），（1，2，0）和（1，0，2）。

接口声明如下：
```
int32_t luna_trans_axis_i8o8(const int8_t *src, int8_t *dst, uint32_t *in_shape, uint32_t *axis, uint32_t n_dims);
int32_t luna_trans_axis_i16o16(const int16_t *src, int16_t *dst, uint32_t *in_shape, uint32_t *axis, uint32_t n_dims);
int32_t luna_trans_axis_i32o32(const int32_t *src, int32_t *dst, uint32_t *in_shape, uint32_t *axis, uint32_t n_dims);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">输出矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 
* 不支持输入输出地址相同。

#### 3.3.8.1 `luna_trans_axis_i8o8`
**API声明如下**
`int32_t luna_trans_axis_i8o8(const int8_t *src, int8_t *dst, uint32_t *in_shape, uint32_t *axis, uint32_t n_dims);`

**功能描述**
该函数用于计算三维矩阵的转置。

**参数**
- `*src1`：[in]输入矩阵的起始地址，元素均为8bit;
- `*dst`：[out]输出矩阵的起始地址，元素均为8bit;
- `in_shape`：[in]输入矩阵的形状大小（C,H,W）;
- `axis`：[in]输出矩阵的维度排布（参考示意图说明）;
- `n_dims`：[in]输入矩阵的维度（只支持3）;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.8.2 `luna_trans_axis_i16o16`
**API声明如下**
`int32_t luna_trans_axis_i16o16(const int16_t *src, int16_t *dst, uint32_t *in_shape, uint32_t *axis, uint32_t n_dims);`

**功能描述**
该函数用于计算三维矩阵的转置。

**参数**
- `*src1`：[in]输入矩阵的起始地址，元素均为16bit;
- `*dst`：[out]输出矩阵的起始地址，元素均为16bit;
- `in_shape`：[in]输入矩阵的形状大小（C,H,W）;
- `axis`：[in]输出矩阵的维度排布（参考示意图说明）;
- `n_dims`：[in]输入矩阵的维度（只支持3）;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.8.3 `luna_trans_axis_i32o32`
**API声明如下**
`int32_t luna_trans_axis_i32o32(const int32_t *src, int32_t *dst, uint32_t *in_shape, uint32_t *axis, uint32_t n_dims);`

**功能描述**
该函数用于计算三维矩阵的转置。

**参数**
- `*src1`：[in]输入矩阵的起始地址，元素均为8bit;
- `*dst`：[out]输出矩阵的起始地址，元素均为8bit;
- `in_shape`：[in]输入矩阵的形状（C,H,W）;
- `axis`：[in]输出矩阵的维度排布（参考示意图说明）;
- `n_dims`：[in]输入矩阵的维度（只支持3）;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.3.9 三维矩阵拷贝

三维矩阵拷贝用于带有行间隔和面间隔的元素拷贝，可用于实现concat\slice\pad等算子。

示意图如下：

![图片](./imgs/mat_copy.jpg)

上图为三维矩阵拷贝示意图，图中。


接口声明如下：
```
int32_t luna_mat_copy_i8o8(int8_t* src, int8_t* dst, uint32_t channel, uint32_t row, uint32_t col, uint32_t i_planar_inv, uint32_t i_row_inv, uint32_t o_planar_inv, uint32_t o_row_inv);
int32_t luna_mat_copy_i16o16(int16_t* src, int16_t* dst, uint32_t channel, uint32_t row, uint32_t col, uint32_t i_planar_inv, uint32_t i_row_inv, uint32_t o_planar_inv, uint32_t o_row_inv);
int32_t luna_mat_copy_i32o32(int32_t* src, int32_t* dst, uint32_t channel, uint32_t row, uint32_t col, uint32_t i_planar_inv, uint32_t i_row_inv, uint32_t o_planar_inv, uint32_t o_row_inv);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">输入矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">输出矩阵</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 
* 不支持输入输出地址相同。
* 当需要拷贝的W很小时效率较差，谨慎使用。

#### 3.3.8.1 `luna_mat_copy_i8o8`
**API声明如下**
`int32_t luna_mat_copy_i8o8(int8_t* src, int8_t* dst, uint32_t channel, uint32_t row, uint32_t col, uint32_t i_planar_inv, uint32_t i_row_inv, uint32_t o_planar_inv, uint32_t o_row_inv);`

**功能描述**
该函数用于三维矩阵拷贝。

**参数**
- `*src`：[in]输入三维矩阵的起始地址，元素均为8bit;
- `*dst`：[out]输出三维矩阵的起始地址，元素均为8bit;
- `channel`：[in]参与拷贝的通道数;
- `row`：[in]参与拷贝的行数;
- `col`：[in]参与拷贝的列数;
- `i_planar_inv`：[in]输入三维矩阵的相邻两平面的间隔（元素个数）;
- `i_row_inv`：[in]输入三维矩阵的相邻两行的间隔（元素个数）;
- `o_planar_inv`：[in]输出三维矩阵的相邻两平面的间隔（元素个数）;
- `o_row_inv`：[in]输出三维矩阵的相邻两行的间隔（元素个数）;


**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.8.1 `luna_mat_copy_i16o16`
**API声明如下**
`int32_t luna_mat_copy_i16o16(int16_t* src, int16_t* dst, uint32_t channel, uint32_t row, uint32_t col, uint32_t i_planar_inv, uint32_t i_row_inv, uint32_t o_planar_inv, uint32_t o_row_inv);`

**功能描述**
该函数用于三维矩阵拷贝。

**参数**
- `*src`：[in]输入三维矩阵的起始地址，元素均为16bit;
- `*dst`：[out]输出三维矩阵的起始地址，元素均为16bit;
- `channel`：[in]参与拷贝的通道数;
- `row`：[in]参与拷贝的行数;
- `col`：[in]参与拷贝的列数;
- `i_planar_inv`：[in]输入三维矩阵的相邻两平面的间隔（元素个数）;
- `i_row_inv`：[in]输入三维矩阵的相邻两行的间隔（元素个数）;
- `o_planar_inv`：[in]输出三维矩阵的相邻两平面的间隔（元素个数）;
- `o_row_inv`：[in]输出三维矩阵的相邻两行的间隔（元素个数）;


**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.3.8.2 `luna_mat_copy_i32o32`
**API声明如下**
`int32_t luna_mat_copy_i32o32(int32_t* src, int32_t* dst, uint32_t channel, uint32_t row, uint32_t col, uint32_t i_planar_inv, uint32_t i_row_inv, uint32_t o_planar_inv, uint32_t o_row_inv);`

**功能描述**
该函数用于三维矩阵拷贝。

**参数**
- `*src`：[in]输入三维矩阵的起始地址，元素均为32bit;
- `*dst`：[out]输出三维矩阵的起始地址，元素均为32bit;
- `channel`：[in]参与拷贝的通道数;
- `row`：[in]参与拷贝的行数;
- `col`：[in]参与拷贝的列数;
- `i_planar_inv`：[in]输入三维矩阵的相邻两平面的间隔（元素个数）;
- `i_row_inv`：[in]输入三维矩阵的相邻两行的间隔（元素个数）;
- `o_planar_inv`：[in]输出三维矩阵的相邻两平面的间隔（元素个数）;
- `o_row_inv`：[in]输出三维矩阵的相邻两行的间隔（元素个数）;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


## 3.4 FFT

本章节主要介绍一些FFT的API，包括复数FFT/IFFT、实数FFT/IFFT等。

FFT（Fast Fourier Transformation）是离散傅氏变换（DFT）的快速算法，即为快速傅氏变换。它是根据离散傅氏变换的奇、偶、虚、实等特性，对离散傅立叶变换的算法进行改进获得的。LUNA FFT是基数为2的蝶形运算的定点FFT算法（Radix-2 FFT）。

FFT定义如下(DFT)：

> $$ X(k) = \sum_{n=0}^{N-1}x(n)W_N^{nk} , k = 0,1,...,N-1 $$
> $$ W_N^{nk} = e^{-j\frac{2\pi}{N}nk} $$

IFFT定义如下(IDFT)：

> $$ x(n) = \sum_{k=0}^{N-1}X(k)W_N^{-nk} , n = 0,1,...,N-1 $$
> $$ W_N^{nk} = e^{-j\frac{2\pi}{N}nk} $$

**注意：**

* 实数rfft/rifft函数为了提高精度，rfft计算后会把最高频点（N/2）的实部合并到零频点（0）的虚部位置，rifft计算前会把零频点（0）的虚部恢复到最高频点（N/2）的实部位置。

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">输入向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>与点数一致</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">输出向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>与点数一致</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="2">输入输出shift</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>4</td>
    </tr>
</table>

点数类型如下：
```
typedef enum fft_points
{
	FFT_64	 = 64,
	FFT_128  = 128,
	FFT_256	 = 256,
	FFT_512	 = 512,
	FFT_1024 = 1024,
}e_fft_points;
```

接口声明如下：

```
int32_t luna_cfft_i32o32(const int32_t *src, int32_t *dst, int32_t *fft_rshift, e_fft_points points);
int32_t luna_cifft_i32o32(const int32_t *src, int32_t *dst, int32_t *fft_rshift, e_fft_points points);
int32_t luna_rfft_i32o32(const int32_t *src, int32_t *dst, int32_t *fft_rshift, e_fft_points points);
int32_t luna_rifft_i32o32(const int32_t *src, int32_t *dst, int32_t *fft_rshift, e_fft_points points);
```

### 3.4.1 复数FFT/IFFT

#### 3.4.1.1 `luna_cfft_i32o32`
**API声明如下**
`int32_t luna_cfft_i32o32(const int32_t *src, int32_t *dst, int32_t *fft_rshift, e_fft_points points);`

**功能描述**
复数FFT的输入数据是全长复频点（包括复频点0...复频点N-1，实虚交织排布），输出数据是全长复频点（包括复频点0...复频点N-1，实虚交织排布）。算法内部为了保证计算不溢出，每级变换都会进行右移操作，最后返回总的右移数。

**参数**
- `*src`：[in]输入向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `*fft_rshift`：[out]输出总的右移数;
- `points`: [in]FFT点数的类型;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.4.1.2 `luna_cifft_i32o32`
**API声明如下**
`int32_t luna_cifft_i32o32(const int32_t *src, int32_t *dst, int32_t *fft_rshift, e_fft_points points);`

**功能描述**
复数IFFT的输入数据是全长复频点（包括复频点0...复频点N-1，实虚交织排布），输出数据是全长复频点（包括复频点0...复频点N-1，实虚交织排布），调用时需要传入FFT返回的右移数。

**参数**
- `*src`：[in]输入向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `*fft_rshift`: [in]输入FFT函数返回的总右移数;
- `points`: [in]FFT点数的类型;


**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.4.2 实数FFT/IFFT

#### 3.4.2.1 `luna_rfft_i32o32`
**API声明如下**
`int32_t luna_rfft_i32o32(const int32_t *src, int32_t *dst, int32_t *fft_rshift, e_fft_points points);`

**功能描述**
实数FFT的输入数据是全长实数点（包括实数0...实数N-1），输出数据是半长复频点（包括复频点0...复频点N/2-1，实虚交织排布）。算法内部为了保证计算不溢出，每级变换都会进行右移操作，最后返回总的右移数。

**参数**
- `*src`：[in]输入向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `*fft_rshift`：[out]输出总的右移数;
- `points`: [in]FFT点数的类型;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.4.2.2 `luna_rifft_i32o32`
**API声明如下**
`int32_t luna_rifft_i32o32(const int32_t *src, int32_t *dst, int32_t *fft_rshift, e_fft_points points);`

**功能描述**
实数IFFT的输入数据是半长复频点（包括频点0...频点N/2-1，实虚交织排布），输出数据是全长实数点（包括实数0...实数N-1），调用时需要传入FFT返回的右移数。

**参数**
- `*src`：[in]输入向量的起始地址，元素均为32bit;
- `*dst`：[out]输出向量的起始地址，元素均为32bit;
- `*fft_rshift`: [in]输入FFT函数返回的总右移数;
- `points`: [in]FFT点数的类型;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

## 3.5 CNN
本章节主要介绍CNN相关API，包括常规卷积、反卷积、Depthwise、Pooling。其中卷积核支持8bit和4bit输入，支持从sharemem、psram、flash中加载weight和bias，支持从sharemem、psram中加载输入，输出必须在sharemem中，CNN所有API数据地址对齐要求：与数据类型保持统一；
对于CNN的计算，需要引入一个新的结构体，它定义了CNN计算所需要的全部参数，如下所示：
```
typedef struct conv_struct_
{
	uint32_t input_c;   //输入通道数
	uint32_t input_w;   //输入宽度
	uint32_t input_h;   //输入高度
	uint32_t output_c;  //输出通道数
	uint32_t output_w;  //输出宽度
	uint32_t output_h;  //输出高度
	uint8_t padding_w_left;    //左padding
	uint8_t padding_w_right;   //右padding
	uint8_t padding_h_up;      //上padding
	uint8_t padding_h_down;    //下padding
	uint8_t weight_w;  //卷积核宽度
	uint8_t weight_h;  //卷积核高度
	uint8_t stride_w;  //水平方向步长
	uint8_t stride_h;  //垂直方向步长
	uint8_t activation_type;   //激活函数类型
	uint8_t positive_shift_value;  //正数shift值
	uint8_t positive_shift_type;   //正数shift类型
	uint8_t negative_shift_value;  //负数shift值
	uint8_t negative_shift_type;   //负数shift类型
	uint8_t is_bias;   //bias使能标志
	uint8_t is_per_chn; //per_chn使能标志
	uint8_t data_mem_type;	// weight(low 4bit) 0:sram, 1:flash, 2:psram, input(high 4bit) 0:sram, 1:flash, 2:psram
	uint8_t ou_bits;   //输出位宽
	uint8_t weight_bits;	//support 4 and 8bit
	uint8_t dilation_w; //空洞卷积w方向参数
	uint8_t dilation_h; //空洞卷积h方向参数
	uint8_t out_padding_w;  //deconv 参数
	uint8_t out_padding_h;  //deconv 参数
	uint8_t batch_num;  //暂未用到
	uint8_t group;  //暂未用到
	uint8_t relu_x;

	uint32_t reserved; // 0-7:   skip_load_input(外部拆kernel)
					   // 8-15:  skip_load_weight(外部拆input)
					   // 16-23: ih_idx(内部拆输入)
					   // 24-31: ic_idx(内部拆kernel)
}conv_struct_t;
```
**部分参数详细说明：**
1）activation_type
激活函数类型，目前支持RELU、PRELU和NO_ACTIVE，参考枚举e_activation_type；
2）positive_shift_type和negative_shift_type
正数shift类型和负数shift类型，目前支持ShiftType_FloorX05和ShiftType_Floor，参考枚举E_ShiftType，ShiftType_FloorX05代表进位，即(floor+0.5)，ShiftType_Floor代表不进位，即(floor)；
3）is_bias
使能bias标志，0：代表不加bias，参数pBias可填写为NULL，1：代表使能bias功能，参数pBias需要填写正确的bias地址，pBias目前是32bit数据。
4）is_per_chn
使能per_channel标志，0：代表不使用per_channel，1：代表使用per_channel功能；
**NOTE：** bias和per_chn共用bias内存，内存排布方式如下图所示：
当 is_bias=true 且 is_per_chn=true 时，代码将 Bias (32-bit) 和 Shift (8-bit) 按 4个通道 (Channel) 为一组进行了交叉混合排列。
每 4 个通道的数据组成一个 20字节 (20 Bytes) 的数据块：
前 16 字节：存放 4 个 int32 的 Bias。
后 4 字节：存放 4 个 int8 的 Shift。

假设 output_c（输出通道数）为 8，内存地址从 0 开始，排布如下：
![图片](./imgs/bias_perchannel.png)

//////////////////////////
```
//激活函数类型枚举
typedef enum activation_type
{
    RELU     = 0,
    PRELU    = 1,
    RELUx	 = 2,
	NO_ACTIVE = 128,
}e_activation_type;

//shift类型枚举
typedef enum ShiftType
{
    ShiftType_FloorX05 = 0, //(floor(x+0.5))
    ShiftType_Floor,
}E_ShiftType;

```
**CNN相关操作限制如下：**
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数类型</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="1">输入</td>
        <td>内存支持</td>
        <td>sram、psram</td>
    </tr>
    <tr>
        <td rowspan="1">输出</td>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">卷积核</td>
        <td>1d h和w方向</td>
        <td>1-12</td>
    </tr>
    <tr>
        <td>2d h和w方向</td>
        <td>1-12</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td rowspan="2">bias</td>
        <td>数值大小</td>
        <td>30bit</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram、psram、flash</td>
    </tr>
    <tr>
        <td rowspan="2">stride</td>
        <td>h 方向</td>
        <td>1/2/4</td>
    </tr>
    <tr>
        <td>w 方向</td>
        <td>1/2/4</td>
    </tr>
    <tr>
        <td rowspan="4">padding</td>
        <td>h 方向上padding</td>
        <td>0-(kernel_h-1)</td>
    </tr>
    <tr>
        <td>h 方向下padding</td>
        <td>0-(kernel_h-1)</td>
    </tr>
    <tr>
        <td>w 方向左padding</td>
        <td>0-(kernel_w-1)</td>
    </tr>
    <tr>
        <td>w 方向右padding</td>
        <td>0-(kernel_w-1)</td>
    </tr>
</table>

**输入数据大小限制**
VenusA平台CNN2d API支持输入数据拆分，只需满足拆分条件即可，拆分条件如下：（CNN1d暂不支持拆分操作）
**Conv2d、Depthwise2d、Pooling2d拆分限制**
![图片](./imgs/split_conv2d_limit.png)
```
以上图为例来说明卷积拆分的限制条件（因FEATURE的C（channel）方向以及左右两边的padding不影响卷积的拆分限制，所以未在图中画出），上图中：
* 白色实线框为输入FEATURE；
* 蓝色实线框为上padding的部分；
* 绿色实现框为下padding的部分；
* 虚线框为拆分后每次卷积的feature；
* 紫色实线框表示kernel；
限制条件描述如下：
1.	拆分后第一次卷积，feature至少包含FEATURE的一行，如图中红色虚线框；
2.	拆分后第二次卷积，feature不能包含上padding部分，如图中绿色虚线框；
3.	拆分后倒数第二次卷积，feature不能包含下padding的部分，如图中蓝色虚线框；
4.	拆分后倒数第一次卷积，feature至少包含FEATURE的一行，如图中橙色虚线框；
5.	输出的卷积结果H能被循环次数整除；
6.	输入的卷积核向下滑动，能刚好框住下padding的最后一行，如图中紫色实线框；
```
**Deconv2d拆分限制**
![图片](./imgs/split_deconv2d_limit.png)
```
上图画出了反卷积拆分的实现方式。输入FEATURE被拆成若干份feature0，feature1，feature2 …… featureN，针对每一份进行反卷积的计算，其中上padding部分和下padding部分只会分别体现在拆分的第一次和最后一次反卷积的feature上，如图中蓝色框和绿色框所示。
另外根据反卷积的stride_h以及kernel_h大小的不同，feature1，feature2 …… featureN会有自己上padding部分，同时它们的高度也会有所调整，总体满足：
(1)	pht0 = padding_ht
(2)	pht1 = pht2 = … = phtN
(3)	h1 = h2 = … = hN >=h0
(4)	phb = padding_hb

其中拆分的限制条件描述如下：
1.	输入FEATURE的高度infmap_h可以被N整除；
2.	对拆分后每一feature进行反卷积计算，需要保证此feature上padding部分的卷积计算，一定本次循环内完成。以上图中紫色框为kernel的情况为例，最极端情况是被紫色框框住的上padding部分最多为1行。其中因为上述（3） 表达式的成立，所以只需要循环第一次的feaure反卷积满足条件即可。
```
**卷积核大小限制**
VenusA平台conv2d和deconv2d api支持卷积核拆分，只需满足拆分条件即可，拆分条件如下：
```
(output_c % 2) == 0;
```
**其它约束条件**
```
padding配置的原理通常为“合理”卷积过程，比如stride为1时 通过padding，卷积后图像要大于输入图像的情况现在的配置不支持。
in_w_after_pad >= weight_w && in_h_after_pad >= weight_h
weight_w >= stride_w && weight_h >= stride_h
反卷积过程  stride为2时 对应的kernel size 只能为 2/3/4/5
           stride为4时 对应的kernel size 只能为 4/5
```

**底层硬件限制条件(供参考)**
```
当数据不满足底层硬件限制时，API会自动进行拆分；
```
![图片](./imgs/driver.png)

**卷积核数据排列方式要求：**
**conv2d**
![图片](./imgs/conv2d_kernel_reshape.png)

**depthwise2d**
![图片](./imgs/depthwise2d_kernel_reshape.png)

**deconv2d**
![图片](./imgs/deconv2d_kernel_reshape.png)


### 3.5.1 Conv1d、Conv2d
Conv2d卷积定义如下：
![图片](./imgs/conv2d.jpg)
Conv1d与Conv2d区别为，Conv1d要求输入h，卷积核h，输出h均为1，Conv1d卷积核大小支持[1-12]，Conv2d卷积核大小支持[1-12]，Conv1d、Conv2d输入源数据地址对齐要求：与输入数据类型统一，卷积核数据地址对齐要求：8bit对齐即可，输出数据地址对齐要求：与输出数据类型统一，不支持源数据地址与输出数据地址一致。
Conv1d、Conv2d卷积核reshape代码参考附录I中reshape_weight_for_conv()函数和reshape_weight_for_conv_4bit()函数。

接口声明如下：
```
int32_t luna_conv1d_i8i4o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_conv1d_i8i4o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_conv1d_i8i4o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_conv1d_i8i8o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_conv1d_i8i8o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_conv1d_i8i8o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_conv2d_i8i4o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_conv2d_i8i4o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_conv2d_i8i4o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_conv2d_i8i8o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_conv2d_i8i8o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_conv2d_i8i8o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);

```

#### 3.5.1.1 `luna_conv1d_i8i4o8`
**API声明如下**
`int32_t luna_conv1d_i8i4o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Conv1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.1.2 `luna_conv1d_i8i4o16`
**API声明如下**
`int32_t luna_conv1d_i8i4o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Conv1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.1.3 `luna_conv1d_i8i4o32`
**API声明如下**
`int32_t luna_conv1d_i8i4o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Conv1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.1.4 `luna_conv1d_i8i8o8`
**API声明如下**
`int32_t luna_conv1d_i8i8o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Conv1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.1.5 `luna_conv1d_i8i8o16`
**API声明如下**
`int32_t luna_conv1d_i8i8o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Conv1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.1.6 `luna_conv1d_i8i8o32`
**API声明如下**
`int32_t luna_conv1d_i8i8o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Conv1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.1.7 `luna_conv2d_i8i4o8`
**API声明如下**
`int32_t luna_conv2d_i8i4o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Conv2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.1.8 `luna_conv2d_i8i4o16`
**API声明如下**
`int32_t luna_conv2d_i8i4o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Conv2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.1.9 `luna_conv2d_i8i4o32`
**API声明如下**
`int32_t luna_conv2d_i8i4o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Conv2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.1.10 `luna_conv2d_i8i8o8`
**API声明如下**
`int32_t luna_conv2d_i8i8o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Conv2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.1.11 `luna_conv2d_i8i8o16`
**API声明如下**
`int32_t luna_conv2d_i8i8o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Conv2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.1.12 `luna_conv2d_i8i8o32`
**API声明如下**
`int32_t luna_conv2d_i8i8o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Conv2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.5.2 Deconv1d、Deconv2d
Deconv2d卷积定义如下：
![图片](./imgs/deconv2d.jpg)
如上图所示，input尺寸为3x3，卷积核尺寸3x3，步长strides=2，左右padding各为1，上下padding各为1，输出尺寸为5x5。
Deconv1d与Deconv2d区别为，Deconv1d要求输入h，卷积核h，输出h均为1，Deconv1d卷积核大小支持[1-12]，Deconv2d卷积核大小支持[1-7]，Deconv1d、Deconv2d输入源数据地址对齐要求：与输入数据类型统一，卷积核数据地址对齐要求：8bit对齐即可，输出数据地址对齐要求：与输出数据类型统一，不支持源数据地址与输出数据地址一致。
反卷积卷积核reshape代码参考附录I中reshape_weight_for_deconv()函数和reshape_weight_for_deconv_4bit()函数。


接口声明如下：
```
int32_t luna_deconv1d_i8i4o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_deconv1d_i8i4o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_deconv1d_i8i4o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_deconv1d_i8i8o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_deconv1d_i8i8o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_deconv1d_i8i8o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_deconv2d_i8i4o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_deconv2d_i8i4o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_deconv2d_i8i4o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_deconv2d_i8i8o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_deconv2d_i8i8o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_deconv2d_i8i8o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
```
#### 3.5.2.1 `luna_deconv1d_i8i4o8`
**API声明如下**
`int32_t luna_deconv1d_i8i4o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Deconv1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.2.2 `luna_deconv1d_i8i4o16`
**API声明如下**
`int32_t luna_deconv1d_i8i4o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Deconv1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.2.3 `luna_deconv1d_i8i4o32`
**API声明如下**
`int32_t luna_deconv1d_i8i4o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Deconv1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.2.4 `luna_deconv1d_i8i8o8`
**API声明如下**
`int32_t luna_deconv1d_i8i8o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Deconv1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.2.5 `luna_deconv1d_i8i8o16`
**API声明如下**
`int32_t luna_deconv1d_i8i8o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Deconv1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.2.6 `luna_deconv1d_i8i8o32`
**API声明如下**
`int32_t luna_deconv1d_i8i8o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Deconv1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.2.7 `luna_deconv2d_i8i4o8`
**API声明如下**
`int32_t luna_deconv2d_i8i4o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Deconv2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.2.8 `luna_deconv2d_i8i4o16`
**API声明如下**
`int32_t luna_deconv2d_i8i4o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Deconv2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.2.9 `luna_deconv2d_i8i4o32`
**API声明如下**
`int32_t luna_deconv2d_i8i4o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Deconv2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.2.10 `luna_deconv2d_i8i8o8`
**API声明如下**
`int32_t luna_deconv2d_i8i8o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Deconv2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.2.11 `luna_deconv2d_i8i8o16`
**API声明如下**
`int32_t luna_deconv2d_i8i8o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Deconv2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.2.12 `luna_deconv2d_i8i8o32`
**API声明如下**
`int32_t luna_deconv2d_i8i8o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Deconv2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;



### 3.5.3 Depthwise1d、Depthwise2d
Depthwise卷积定义如下：
![图片](./imgs/depthwise2d.jpg)
不同于常规卷积操作，Depthwise Convolution的一个卷积核负责一个通道，一个通道只被一个卷积核卷积。Depthwise Convolution完成后的Feature map数量与输入层的通道数相同，无法扩展Feature map。而且这种运算对输入层的每个通道独立进行卷积运算，没有有效的利用不同通道在相同空间位置上的Feature信息。因此需要Pointwise Convolution(卷积核为1x1的常规卷积)来将这些Feature map进行组合生成新的Feature map。
Depthwise输入源数据地址对齐要求：与输入数据类型统一，卷积核数据地址对齐要求：8bit对齐即可，输出数据地址对齐要求：与输出数据类型统一，不支持源数据地址与输出数据地址一致。
Depthwise1d与Depthwise2d区别为，Depthwise1d要求输入h，卷积核h，输出h均为1，Depthwise1d卷积核大小支持[1-12]，Depthwise2d卷积核大小支持[1-7]；
Depthwise卷积核reshape代码参考附录I中reshape_weight_for_depthwise()函数和reshape_weight_for_depthwise_4bit()函数。

接口声明如下：
```
int32_t luna_depthwise1d_i8i4o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_depthwise1d_i8i4o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_depthwise1d_i8i4o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_depthwise1d_i8i8o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_depthwise1d_i8i8o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_depthwise1d_i8i8o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_depthwise2d_i8i4o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_depthwise2d_i8i4o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_depthwise2d_i8i4o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_depthwise2d_i8i8o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_depthwise2d_i8i8o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_depthwise2d_i8i8o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
```

#### 3.5.3.1 `luna_depthwise1d_i8i4o8`
**API声明如下**
`int32_t luna_depthwise1d_i8i4o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Depthwise1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.3.2 `luna_depthwise1d_i8i4o16`
**API声明如下**
`int32_t luna_depthwise1d_i8i4o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Depthwise1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.3.3 `luna_depthwise1d_i8i4o32`
**API声明如下**
`int32_t luna_depthwise1d_i8i4o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Depthwise1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.3.4 `luna_depthwise1d_i8i8o8`
**API声明如下**
`int32_t luna_depthwise1d_i8i8o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Depthwise1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.3.5 `luna_depthwise1d_i8i8o16`
**API声明如下**
`int32_t luna_depthwise1d_i8i8o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Depthwise1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.3.6 `luna_depthwise1d_i8i8o32`
**API声明如下**
`int32_t luna_depthwise1d_i8i8o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Depthwise1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.3.7 `luna_depthwise2d_i8i4o8`
**API声明如下**
`int32_t luna_depthwise2d_i8i4o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Depthwise2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.3.8 `luna_depthwise2d_i8i4o16`
**API声明如下**
`int32_t luna_depthwise2d_i8i4o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Depthwise2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.3.9 `luna_depthwise2d_i8i4o32`
**API声明如下**
`int32_t luna_depthwise2d_i8i4o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Depthwise2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为4bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.3.10 `luna_depthwise2d_i8i8o8`
**API声明如下**
`int32_t luna_depthwise2d_i8i8o8(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Depthwise2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.3.11 `luna_depthwise2d_i8i8o16`
**API声明如下**
`int32_t luna_depthwise2d_i8i8o16(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Depthwise2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.3.12 `luna_depthwise2d_i8i8o32`
**API声明如下**
`int32_t luna_depthwise2d_i8i8o32(const int8_t *p_in, int8_t *p_weight, int32_t *p_bias, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Depthwise2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_weight`：[in]卷积核起始地址，元素均为8bit;
- `*p_bias`：[in]卷积bias起始地址，元素均为32bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.5.4 Pooling1d、Pooling2d
Pooling定义如下：
池化层（Pooling），用于池化操作，也被称为下采样层。目的是降低特征的维度，减少计算量，同时可以避免过拟合问题。常用的Pooling方式有两种，maxpooling和meanpooling，顾名思义，maxpooling是求Pooling区间最大值，meanpooling是求Pooling区间平均值，下图为maxpooling示例。Pooling1d与Pooling2d区别为，Pooling1d要求输入h，卷积核h，输出h均为1，Pooling1d卷积核大小支持[1-12]，Pooling2d卷积核大小支持[1-7]；
![图片](./imgs/pooling2d.jpg)

接口声明如下：
```
int32_t luna_max_pooling1d_i8o8(const int8_t *p_in, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_max_pooling1d_i8o16(const int8_t *p_in, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_max_pooling1d_i8o32(const int8_t *p_in, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_mean_pooling1d_i8o8(const int8_t *p_in, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_mean_pooling1d_i8o16(const int8_t *p_in, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_mean_pooling1d_i8o32(const int8_t *p_in, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_max_pooling2d_i8o8(const int8_t *p_in, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_max_pooling2d_i8o16(const int8_t *p_in, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_max_pooling2d_i8o32(const int8_t *p_in, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_mean_pooling2d_i8o8(const int8_t *p_in, int8_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_mean_pooling2d_i8o16(const int8_t *p_in, int16_t *p_out, luna_cnn_static_para_t *conv_para_);
int32_t luna_mean_pooling2d_i8o32(const int8_t *p_in, int32_t *p_out, luna_cnn_static_para_t *conv_para_);
```

#### 3.5.4.1 `luna_max_pooling1d_i8o8`
**API声明如下**
`int32_t luna_max_pooling1d_i8o8(const int8_t *p_in, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Maxpooling1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.4.2 `luna_max_pooling1d_i8o16`
**API声明如下**
`int32_t luna_max_pooling1d_i8o16(const int8_t *p_in, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Maxpooling1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.4.3 `luna_max_pooling1d_i8o32`
**API声明如下**
`int32_t luna_max_pooling1d_i8o32(const int8_t *p_in, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Maxpooling1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.4.4 `luna_mean_pooling1d_i8o8`
**API声明如下**
`int32_t luna_mean_pooling1d_i8o8(const int8_t *p_in, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Meanpooling1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

**注意：** 计算结果为卷积核区间内数据累加结果，无除法操作；


#### 3.5.4.5 `luna_mean_pooling1d_i8o16`
**API声明如下**
`int32_t luna_mean_pooling1d_i8o16(const int8_t *p_in, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Meanpooling1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

**注意：** 计算结果为卷积核区间内数据累加结果，无除法操作；


#### 3.5.4.6 `luna_mean_pooling1d_i8o32`
**API声明如下**
`int32_t luna_mean_pooling1d_i8o32(const int8_t *p_in, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Meanpooling1d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

**注意：** 计算结果为卷积核区间内数据累加结果，无除法操作；


#### 3.5.4.7 `luna_max_pooling2d_i8o8`
**API声明如下**
`int32_t luna_max_pooling2d_i8o8(const int8_t *p_in, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Maxpooling2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.4.8 `luna_max_pooling2d_i8o16`
**API声明如下**
`int32_t luna_max_pooling2d_i8o16(const int8_t *p_in, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Maxpooling2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.4.9 `luna_max_pooling2d_i8o32`
**API声明如下**
`int32_t luna_max_pooling2d_i8o32(const int8_t *p_in, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Maxpooling2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.5.4.10 `luna_mean_pooling2d_i8o8`
**API声明如下**
`int32_t luna_mean_pooling2d_i8o8(const int8_t *p_in, int8_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Meanpooling2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为8bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

**注意：** 计算结果为卷积核区间内数据累加结果，无除法操作；


#### 3.5.4.11 `luna_mean_pooling2d_i8o16`
**API声明如下**
`int32_t luna_mean_pooling2d_i8o16(const int8_t *p_in, int16_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Meanpooling2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为16bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

**注意：** 计算结果为卷积核区间内数据累加结果，无除法操作；


#### 3.5.4.12 `luna_mean_pooling2d_i8o32`
**API声明如下**
`int32_t luna_mean_pooling2d_i8o32(const int8_t *p_in, int32_t *p_out, luna_cnn_static_para_t *conv_para_);`

**功能描述**
该函数用于Meanpooling2d的计算。

**参数**
- `*p_in`：[in]卷积输入数据起始地址，元素均为8bit;
- `*p_out`：[out]卷积输出的起始地址，元素均为32bit;
- `*conv_para_`：[in]卷积的参数结构体，该结构体参数打包需要调用附录II中luna_split_conv_para_pack()函数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

**注意：** 计算结果为卷积核区间内数据累加结果，无除法操作；



## 3.6 杂项

### 3.6.1 memcpy

该函数用于共享内存之间的内存拷贝。

接口声明如下：
```
int32_t luna_memcpy_i8o8(int8_t* dst, int8_t* src, uint32_t size);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram/psram/flash</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

#### 3.6.1.1 `luna_memcpy_i8o8`
**API声明如下**
`int32_t luna_memcpy_i8o8(int8_t* dst, int8_t* src, uint32_t size);`

**功能描述**
该函数用于共享内存之间的内存拷贝。

**参数**
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `*src`：[in]输入向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.6.2 memset

该函数用于给指定的共享内存填充指定的值。

接口声明如下：
```
int32_t luna_memset_i8o8(int8_t *dst, int8_t value, uint32_t size);
int32_t luna_memset_i16o16(int16_t *dst, int16_t value, uint32_t size);
int32_t luna_memset_i32o32(int32_t *dst, int32_t value, uint32_t size);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>


#### 3.6.2.1 `luna_memset_i8o8`
**API声明如下**
`int32_t luna_memset_i8o8(int8_t *dst, int8_t value, uint32_t size);`

**功能描述**
该函数用于给指定的共享内存填充指定的值。

**参数**
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `value`：[in]填充给定值，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;



#### 3.6.2.2 `luna_memset_i16o16`
**API声明如下**
`int32_t luna_memset_i16o16(int16_t *dst, int16_t value, uint32_t size);`

**功能描述**
该函数用于给指定的共享内存填充指定的值。

**参数**
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `value`：[in]填充给定值，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.6.2.2 `luna_memset_i32o32`
**API声明如下**
`int32_t luna_memset_i32o32(int32_t *dst, int32_t value, uint32_t size);`

**功能描述**
该函数用于给指定的共享内存填充指定的值。

**参数**
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `value`：[in]填充给定值，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.6.3 relu

公式定义如下：
> $$
> f(x) = 
> \begin{cases}
> 0  & \text{ if } x \lt 0 \\
> x  & \text{ if } x \ge 0
> \end{cases}
> $$

接口声明如下：
```
int32_t luna_relu_i8o8(const int8_t *src, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_relu_i8o16(const int8_t *src, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_relu_i8o32(const int8_t *src, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_relu_i16o8(const int16_t *src, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_relu_i16o16(const int16_t *src, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_relu_i16o32(const int16_t *src, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_relu_i32o8(const int32_t *src, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_relu_i32o16(const int32_t *src, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_relu_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>右移位</td>
        <td>右移位</td>
        <td>范围[0-63],特殊情况做特殊说明</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同（输出数据类型小于等于输入数据类型）

#### 3.6.3.1 `luna_relu_i8o8`
**API声明如下**
`int32_t luna_relu_i8o8(const int8_t *src, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算relu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.3.2 `luna_relu_i8o16`
**API声明如下**
`int32_t luna_relu_i8o16(const int8_t *src, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算relu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.6.3.3 `luna_relu_i8o32`
**API声明如下**
`int32_t luna_relu_i8o32(const int8_t *src, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述** 
该函数用于计算relu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.3.4 `luna_relu_i16o8`
**API声明如下**
`int32_t luna_relu_i8o8(const int16_t *src, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算relu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.3.5 `luna_relu_i16o16`
**API声明如下**
`int32_t luna_relu_i16o16(const int16_t *src, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算relu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.6.3.6 `luna_relu_i16o32`
**API声明如下**
`int32_t luna_relu_i16o32(const int16_t *src, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述** 
该函数用于计算relu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.6.3.7 `luna_relu_i32o8`
**API声明如下**
`int32_t luna_relu_i32o8(const int32_t *src, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算relu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.3.8 `luna_relu_i32o16`
**API声明如下**
`int32_t luna_relu_i32o16(const int32_t *src, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算relu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.3.9 `luna_relu_i32o32`
**API声明如下**
`int32_t luna_relu_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算relu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.6.4 prelu

公式定义如下：
> $$
> f(x) = 
> \begin{cases}
> x >> slope  & \text{ if } x \lt 0 \\
> x  & \text{ if } x \ge 0
> \end{cases}
> $$

接口声明如下：
```
int32_t luna_prelu_i8o8(const int8_t *src, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_prelu_i8o16(const int8_t *src, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_prelu_i8o32(const int8_t *src, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_prelu_i16o8(const int16_t *src, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_prelu_i16o16(const int16_t *src, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_prelu_i16o32(const int16_t *src, int32_t *dst, uint32_t size, uint32_t shift);
int32_t luna_prelu_i32o8(const int32_t *src, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_prelu_i32o16(const int32_t *src, int16_t *dst, uint32_t size, uint32_t shift);
int32_t luna_prelu_i32o32(const int32_t *src, int32_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td>右移位</td>
        <td>右移位</td>
        <td>范围[0-63],并且右移位与斜率移位总共不能超过63</td>
    </tr>
    <tr>
        <td>斜率移位</td>
        <td>斜率移位</td>
        <td>范围[0-63],并且右移位与斜率移位总共不能超过63</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同（输出数据类型小于等于输入数据类型）

#### 3.6.4.1 `luna_prelu_i8o8`
**API声明如下**
`int32_t luna_prelu_i8o8(const int8_t *src, uint32_t slope, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算prelu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为8bit;
- `slope`：[in]负值斜率对应的右移位数;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.4.2 `luna_prelu_i8o16`
**API声明如下**
`int32_t luna_prelu_i8o8(const int8_t *src, uint32_t slope, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算prelu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为8bit;
- `slope`：[in]负值斜率对应的右移位数;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.4.3 `luna_prelu_i8o32`
**API声明如下**
`int32_t luna_prelu_i8o32(const int8_t *src, uint32_t slope, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算prelu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为8bit;
- `slope`：[in]负值斜率对应的右移位数;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.6.4.4 `luna_prelu_i16o8`
**API声明如下**
`int32_t luna_prelu_i16o8(const int16_t *src, uint32_t slope, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算prelu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为16bit;
- `slope`：[in]负值斜率对应的右移位数;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.4.5 `luna_prelu_i16o16`
**API声明如下**
`int32_t luna_prelu_i8o8(const int16_t *src, uint32_t slope, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算prelu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为16bit;
- `slope`：[in]负值斜率对应的右移位数;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.4.6 `luna_prelu_i16o32`
**API声明如下**
`int32_t luna_prelu_i8o32(const int16_t *src, uint32_t slope, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算prelu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为16bit;
- `slope`：[in]负值斜率对应的右移位数;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.6.4.7 `luna_prelu_i32o8`
**API声明如下**
`int32_t luna_prelu_i32o8(const int32_t *src, uint32_t slope, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算prelu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `slope`：[in]负值斜率对应的右移位数;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.4.8 `luna_prelu_i32o16`
**API声明如下**
`int32_t luna_prelu_i32o8(const int32_t *src, uint32_t slope, int16_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算prelu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `slope`：[in]负值斜率对应的右移位数;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.4.9 `luna_prelu_i32o32`
**API声明如下**
`int32_t luna_prelu_i32o32(const int32_t *src, uint32_t slope, int32_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算prelu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `slope`：[in]负值斜率对应的右移位数;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.6.5 sigmoid

公式定义如下：
> $$
> f(x) = \frac{1}{1 + e^{-x}} 
> $$

输入格式为Q4.27，包括1个符号位、4个整数位和27个小数位，输入范围为[-16,16)。输出格式为Q31和Q7，Q31包括1个符号位、0个整数位和31个小数位，Q7包括1个符号位、0个整数位和7个小数位。

接口声明如下：
```
int32_t luna_sigmoid_i32o8(const int32_t *src, int8_t *dst, uint32_t size);
int32_t luna_sigmoid_i32o16(const int32_t *src, int16_t *dst, uint32_t size);
int32_t luna_sigmoid_i32o32(const int32_t *src, int32_t *dst, uint32_t size);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同

#### 3.6.5.1 `luna_sigmoid_i32o8`
**API声明如下**
`int32_t luna_sigmoid_i32o8(const int32_t *src, int8_t *dst, uint32_t size);`

**功能描述**
该函数用于计算sigmoid函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.5.2 `luna_sigmoid_i32o16`
**API声明如下**
`int32_t luna_sigmoid_i32o16(const int32_t *src, int16_t *dst, uint32_t size);`

**功能描述**
该函数用于计算sigmoid函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.5.3 `luna_sigmoid_i32o32`
**API声明如下**
`int32_t luna_sigmoid_i32o32(const int32_t *src, int32_t *dst, uint32_t size);`

**功能描述**
该函数用于计算sigmoid函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.6.6 tanh

公式定义如下：
> $$
> f(x) = \frac{e^{x} - e^{-x}}{e^{x} + e^{-x}} 
> $$

输入格式为Q4.27，包括1个符号位、4个整数位和27个小数位，输入范围为[-16,16)。输出格式为Q31和Q7，Q31包括1个符号位、0个整数位和31个小数位，Q7包括1个符号位、0个整数位、7个小数位。

接口声明如下：
```
int32_t luna_tanh_i32o8(const int32_t *src, int8_t *dst, uint32_t size);
int32_t luna_tanh_i32o32(const int32_t *src, int32_t *dst, uint32_t size);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同

#### 3.6.6.1 `luna_tanh_i32o8`
**API声明如下**
`int32_t luna_tanh_i32o8(const int32_t *src, int8_t *dst, uint32_t size);`

**功能描述**
该函数用于计算tanh函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.6.6.2 `luna_tanh_i32o16`
**API声明如下**
`int32_t luna_tanh_i32o16(const int32_t *src, int16_t *dst, uint32_t size);`

**功能描述**
该函数用于计算tanh函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.6.3 `luna_tanh_i32o32`
**API声明如下**
`int32_t luna_tanh_i32o32(const int32_t *src, int32_t *dst, uint32_t size);`

**功能描述**
该函数用于计算tanh函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.6.7 gelu

公式定义如下：
> $$
> f(x) = 0.5x \left( 1 + \tanh \left( \sqrt{\frac{2}{\pi}} (x + 0.044715x^3) \right) \right)
> $$

输入格式为Q4.27，包括1个符号位、4个整数位和27个小数位，输入范围为[-16,16)。输出格式为Q31和Q7，Q31包括1个符号位、0个整数位和31个小数位，Q7包括1个符号位、0个整数位和7个小数位。

接口声明如下：
```
int32_t luna_gelu_i32o8(const int32_t *src, int8_t *dst, uint32_t size);
int32_t luna_gelu_i32o16(const int32_t *src, int16_t *dst, uint32_t size);
int32_t luna_gelu_i32o32(const int32_t *src, int32_t *dst, uint32_t size);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同

#### 3.6.5.1 `luna_gelu_i32o8`
**API声明如下**
`int32_t luna_gelu_i32o8(const int32_t *src, int8_t *dst, uint32_t size);`

**功能描述**
该函数用于计算gelu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.5.2 `luna_gelu_i32o16`
**API声明如下**
`int32_t luna_gelu_i32o16(const int32_t *src, int16_t *dst, uint32_t size);`

**功能描述**
该函数用于计算gelu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.5.3 `luna_gelu_i32o32`
**API声明如下**
`int32_t luna_gelu_i32o32(const int32_t *src, int32_t *dst, uint32_t size);`

**功能描述**
该函数用于计算gelu函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;



### 3.6.8 swish

公式定义如下：
> $$
> f(x) = x \cdot \frac{1}{1 + e^{-x}}
> $$

输入格式为Q4.27，包括1个符号位、4个整数位和27个小数位，输入范围为[-16,16)。输出格式为Q31和Q7，Q31包括1个符号位、0个整数位和31个小数位，Q7包括1个符号位、0个整数位和7个小数位。

接口声明如下：
```
int32_t luna_swish_i32o8(const int32_t *src, int8_t *dst, uint32_t size);
int32_t luna_swish_i32o16(const int32_t *src, int16_t *dst, uint32_t size);
int32_t luna_swish_i32o32(const int32_t *src, int32_t *dst, uint32_t size);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同

#### 3.6.5.1 `luna_swish_i32o8`
**API声明如下**
`int32_t luna_swish_i32o8(const int32_t *src, int8_t *dst, uint32_t size);`

**功能描述**
该函数用于计算swish函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.5.2 `luna_swish_i32o16`
**API声明如下**
`int32_t luna_swish_i32o16(const int32_t *src, int16_t *dst, uint32_t size);`

**功能描述**
该函数用于计算swish函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.5.3 `luna_swish_i32o32`
**API声明如下**
`int32_t luna_swish_i32o32(const int32_t *src, int32_t *dst, uint32_t size);`

**功能描述**
该函数用于计算swish函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;



### 3.6.9 relux

公式定义如下：
> $$
> f(x) = 
> \begin{cases}
> 0  & \text{ if } x \lt 0 \\
> x  & \text{ if } x \ge 0 \lt val \\
> val  & \text{ if } x \ge val
> \end{cases}
> $$


接口声明如下：
```
int32_t luna_relux_i8o8(const int8_t *src, const int8_t x, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_relux_i16o8(const int16_t *src, const int8_t x, int8_t *dst, uint32_t size, uint32_t shift);
int32_t luna_relux_i32o8(const int32_t *src, const int8_t x, int8_t *dst, uint32_t size, uint32_t shift);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同

#### 3.6.7.1 `luna_relux_i8o8`
**API声明如下**
`int32_t luna_relux_i8o8(const int8_t *src, const int8_t x, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算Relux。

**参数**
- `*src`：[in]输入向量起始地址，元素均为8bit;
- `x`：[in]relux限制值，8bit数据;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.7.2 `luna_relux_i16o8`
**API声明如下**
`int32_t luna_relux_i16o8(const int16_t *src, const int8_t x, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算Relux。

**参数**
- `*src`：[in]输入向量起始地址，元素均为16bit;
- `x`：[in]relux限制值，8bit数据;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


#### 3.6.7.3 `luna_relux_i32o8`
**API声明如下**
`int32_t luna_relux_i32o8(const int32_t *src, const int8_t x, int8_t *dst, uint32_t size, uint32_t shift);`

**功能描述**
该函数用于计算Relux。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `x`：[in]relux限制值，8bit数据;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `size`：[in]向量的长度，即元素个数;
- `shift`：[in]输出结果的右移位数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;



### 3.6.10 exp

公式定义如下：
> $$
> f(x) = e^{x}
> $$

输入格式为Q6.25，包括1个符号位、6个整数位和25个小数位，输入范围为[-64,0)。输出格式为Q8.23，包括1个符号位、8个整数位和23个小数位。

接口声明如下：
```
int32_t luna_exp_i32o32(const int32_t *src, int32_t *dst, uint32_t size);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 支持输入输出地址相同

#### 3.6.8.1 `luna_exp_i32o32`
**API声明如下**
`int32_t luna_exp_i32o32(const int32_t *src, int32_t *dst, uint32_t size);`

**功能描述**
该函数用于计算exp函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.6.11 softmax

公式定义如下：
> $$
> f(x_i) = \frac{e^{x_i}}{\sum_{i=0}^{N-1}e^{x_i} }
> $$

输入格式为Q6.25，包括1个符号位、6个整数位和25个小数位。输出格式为Q16.15，包括1个符号位、16个整数位和15个小数位。

接口声明如下：
```
int32_t luna_softmax_i32o32(const int32_t *src, int32_t *dst, uint32_t size);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 
* 不支持输入输出地址相同。
* 最大长度不能超过2048个元素。

#### 3.6.9.1 `luna_softmax_i32o32`
**API声明如下**
`int32_t luna_softmax_i32o32(const int32_t *src, int32_t *dst, uint32_t size);`

**功能描述**
该函数用于计算softmax函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

### 3.6.12 logsoftmax

公式定义如下：
> $$
> f(x_i) = ln( \frac{e^{x_i}}{\sum_{i=0}^{N-1}e^{x_i} } )
> $$

输入格式为Q6.25，包括1个符号位、6个整数位和25个小数位。输出格式为Q16.15，包括1个符号位、16个整数位和15个小数位。

接口声明如下：
```
int32_t luna_logsoftmax_i32o32(const int32_t *src, int32_t *dst, uint32_t size);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

**注意：** 
* 不支持输入输出地址相同。

#### 3.6.10.1 `luna_logsoftmax_i32o32`
**API声明如下**
`int32_t luna_logsoftmax_i32o32(const int32_t *src, int32_t *dst, uint32_t size);`

**功能描述**
该函数用于计算logsoftmax函数值。

**参数**
- `*src`：[in]输入向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `size`：[in]向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;


### 3.6.13 lut

该函数用于实现查表功能。

接口声明如下：
```
int32_t luna_lut_i8o8(const int8_t *data, uint8_t *index, int8_t *dst, uint32_t data_size, uint32_t index_size);
int32_t luna_lut_i16o16(const int16_t *data, uint16_t *index, int16_t *dst, uint32_t data_size, uint32_t index_size);
int32_t luna_lut_i32o32(const int32_t *data, uint32_t *index, int32_t *dst, uint32_t data_size, uint32_t index_size);
```

相关操作约束如下：
<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">参数</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束类别</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">约束大小</th>
    </tr>
    <tr>
        <td rowspan="3">源向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
    <tr>
        <td rowspan="3">目标向量</td>
        <td>地址对齐</td>
        <td>与输入类型一致</td>
    </tr>
    <tr>
        <td>字节大小</td>
        <td>无</td>
    </tr>
    <tr>
        <td>内存支持</td>
        <td>sram</td>
    </tr>
</table>

查表计算中数据表大小限制和待查询索引大小详细说明，如下表：(下述大小表示的是元素的个数)

<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">精度类型</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">表项大小限制</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">查询大小限制</th>
    </tr>
    <tr>
        <td>8bit查表</td>
        <td>256</td>
        <td>无</td>
    </tr>
    <tr>
        <td>16bit查表</td>
        <td>16K </td>
        <td>无</td>
    </tr>
    <tr>
        <td>32bit查表</td>
        <td>16K</td>
        <td>无</td>
    </tr>
</table>

**注意：** 
* 不支持输入输出地址相同。

#### 3.6.13.1 `luna_lut_i8o8`
**API声明如下**
`int32_t luna_lut_i8o8(const int8_t *data, uint8_t *index, int8_t *dst, uint32_t data_size, uint32_t index_size);`

**功能描述**
该函数用于计算lut函数值。

**参数**
- `*data`：[in]表项向量起始地址，元素均为8bit;
- `*index`：[in]查询向量起始地址，元素均为8bit;
- `*dst`：[out]输出向量起始地址，元素均为8bit;
- `data_size`：[in]表项向量的长度，即元素个数;
- `index_size`：[in]查询向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.13.2 `luna_lut_i16o16`
**API声明如下**
`int32_t luna_lut_i16o16(const int16_t *data, uint16_t *index, int16_t *dst, uint32_t data_size, uint32_t index_size);`

**功能描述**
该函数用于计算lut函数值。

**参数**
- `*data`：[in]表项向量起始地址，元素均为16bit;
- `*index`：[in]查询向量起始地址，元素均为16bit;
- `*dst`：[out]输出向量起始地址，元素均为16bit;
- `data_size`：[in]表项向量的长度，即元素个数;
- `index_size`：[in]查询向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

#### 3.6.13.3 `luna_lut_i32o32`
**API声明如下**
`int32_t luna_lut_i32o32(const int32_t *data, uint32_t *index, int32_t *dst, uint32_t data_size, uint32_t index_size);`

**功能描述**
该函数用于计算lut函数值。

**参数**
- `*data`：[in]表项向量起始地址，元素均为32bit;
- `*index`：[in]查询向量起始地址，元素均为32bit;
- `*dst`：[out]输出向量起始地址，元素均为32bit;
- `data_size`：[in]表项向量的长度，即元素个数;
- `index_size`：[in]查询向量的长度，即元素个数;

**返回值**
- `int32_t`：返回0代表API执行成功，其余为错误;

# 4 附录
## 附录I
### Conv2d卷积核排布方式参考代码
**参考reshape_weight_for_conv和reshape_weight_for_conv_4bit函数**
[参考代码](../../../modules/luna_sim/luna_cnn_tools.c)

### Depthwise2d卷积核排布方式参考代码
**参考reshape_weight_for_depthwise和reshape_weight_for_depthwise_4bit函数**
[参考代码](../../../modules/luna_sim/luna_cnn_tools.c)

### Deconv2d卷积核排布方式参考代码
**参考reshape_weight_for_deconv和reshape_weight_for_deconv_4bit函数**
[参考代码](../../../modules/luna_sim/luna_cnn_tools.c)

## 附录II
### Conv2d、Depthwise2d、Pooling2d参数打包参考代码
**参考luna_split_conv_para_pack函数**
[参考代码](../../../modules/luna_sim/luna_cnn_tools.c)

### Deconv2d参数打包参考代码
**参考luna_split_deconv_para_pack函数**
[参考代码](../../../modules/luna_sim/luna_cnn_tools.c)


## 附录III
### CNN离线参数打包接口调用示例
**Conv2d、Depthwise2d、Pooling2d离线操作**
```
step1: 从onnx图中获取参数填充(conv_struct_t *conv_struct_)结构体；
step2：针对Conv2d和Depthwise2d weight重排；
    * Conv2d算子调用reshape_weight_for_conv或reshape_weight_for_conv_4bit接口；
    * Depthwise2d算子调用reshape_weight_for_depthwise或reshape_weight_for_depthwise_4bit接口；
    * Pooling2d算子忽略step2；
step3：onnx参数转luna离线参数；
    * Conv2d、Depthwise2d、Pooling2d算子调用luna_split_conv_para_pack接口；
step4：将step3得到的离线参数(luna_cnn_static_para_t *p_cnn_static_para)传入luna算子接口即可；
```

**Deconv2d离线操作**
```
step1: 从onnx图中获取参数填充(conv_struct_t *conv_struct_)结构体；
step2：调用luna_deconv_torch2convst()接口修改conv_struct_结构体；
step3：调用reshape_weight_for_deconv或reshape_weight_for_deconv_4bit接口对weight进行重排；
step4：onnx参数转luna离线参数；
    * Deconv2d算子调用luna_split_deconv_para_pack接口；
step5：将step3得到的离线参数(luna_cnn_static_para_t *p_cnn_static_para)传入luna算子接口即可；
```

