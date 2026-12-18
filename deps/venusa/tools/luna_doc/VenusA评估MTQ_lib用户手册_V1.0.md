**VenusA平台LUNA_MTQ用户手册_V1.0.0.MD**。

---

# VenusA平台LUNA_MTQ用户手册_V1.0.0.MD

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
        <td>2026-1-29</td>
        <td><1.0.0></td>
        <td>初始版本</td>
        <td>yswang</td>
    </tr>
</table>

# 1 VenusA平台LUNA_MTQ介绍
---
**LUNA MTQ（Multi-Task Queue，多任务队列）** 是 VenusA 平台中用于驱动 **LUNA 硬件加速器** 的核心任务交互模块。它位于上层算法/算子调用与底层硬件调度引擎之间，通过 **提交队列 SQ（Submit Queue）** 与 **完成队列 CQ（Completion Queue）** 组织任务流，并以 C 语言 API 的形式提供任务提交、队列管理、通道调度与完成回收能力。

与“直接调用 LUNA 硬件加速器（同步、逐次启动并等待）”相比，MTQ 的价值在于将“参数准备/启动/等待”等控制开销从关键路径中抽离出来，使任务可以以队列化方式连续提交，并由硬件侧按通道与优先级进行调度执行。

## 1.1 使用 MTQ 的收益（相对直接调用）
1. **降低调度开销**：可将参数构建、启动触发、中断等待等操作从单次算子调用中优化掉，减少 Host 侧频繁介入带来的耗时。  
2. **支持全异步执行**：任务提交后可立即返回，Host CPU 可并行处理其他业务逻辑，提高系统整体吞吐。  
3. **支持多任务并发**：支持多个通道并发提交与执行，适用于多路业务场景；并可在算子粒度进行时间片切换（由调度策略决定）。  
4. **具备可扩展性**：便于后续在芯片迭代中扩展到多 LUNA/NPU 调度，同时保持软件接口与上层调用方式稳定。

## 1.2 采用 MTQ 的代价与约束
1. **内存占用增加**：全异步/队列化执行需要为 SQ/CQ 以及任务参数保留内存；在任务完成前，这些内存不可释放或复用。  
2. **并发隔离要求**：多任务并发时，每个任务（或每个通道）的共享内存/参数区应相互独立，避免数据覆盖与访问冲突。  

## 1.3 模块分层与适用场景
为适配不同开发角色与控制粒度需求，本模块按功能划分为两层：

1. **MTQ Application 层（调度层）**：对应 `luna_scheduler_math.h`  
   - 面向应用开发/模型推理集成；  
   - 提供更易用的高级能力：静态/动态任务流管理、同步等待、单指令封装执行等；  
   - 适用于“希望快速接入、减少硬件细节关注”的场景。  

2. **MTQ HAL 层（硬件抽象层）**：对应 `luna_mtq_math.h`  
   - 面向驱动开发/底层调试与性能分析；  
   - 更贴近硬件寄存器与门铃行为：通道配置、队列指针维护、状态查询、中断/事件回调注册等；  
   - 适用于“需要精细控制队列与时序、或进行底层问题定位”的场景。  

> 选用建议：一般应用优先使用 **Scheduler（Application 层）**；只有在需要定制通道/中断/队列细节或进行底层调试时再使用 **HAL 层**。

它们的函数声明分别对应于下面的头文件：
```c
    luna_mtq_math.h
    luna_scheduler_math.h
```
用户在使用 LUNA 硬件加速功能前，需包含上述头文件，并确保物理内存空间（SQ/CQ 队列内存）已正确分配。

## 1.4 MTQ 整体功能框架设计

MTQ整体框架功能模块如下：

![图片](./imgs/mtq_modules.jpg)


MTQ单个队列如下：

![图片](./imgs/mtq_queue.jpg)


MTQ主要寄存器和中断事件如下：

![图片](./imgs/mtq_registers_irq_events.jpg)


MTQ应用层调用流程如下：

![图片](./imgs/mtq_func_calls.jpg)


MTQ应用层构建队列内存视图如下：

![图片](./imgs/mtq_queue_memory_layout.jpg)


# 2 VenusA平台LUNA_MTQ API概览
---
表1列出了MTQ与Scheduler模块已支持的所有API。

<table>
    <tr>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">分类</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">函数名</th>
        <th style="text-align:center; font-weight:bold; background-color:lightgray;">描述</th>
    </tr>
    <tr>
        <th colspan="3", style="text-align:center; font-weight:bold; background-color:lightcyan;">MTQ Application 层 (调度接口)</th>
    </tr>
    <tr>
        <td rowspan="1">初始化</td>
        <td>luna_scheduler_init</td>
        <td>调度器初始化（内部调用 MTQ init）</td>
    </tr>
    <tr>
        <td rowspan="1">逆初始化</td>
        <td>luna_scheduler_deinit</td>
        <td>调度器逆初始化</td>
    </tr>
    <tr>
        <td rowspan="1">静态流执行</td>
        <td>luna_scheduler_run_static</td>
        <td>配置并启动一个固定长度的任务序列</td>
    </tr>
    <tr>
        <td rowspan="1">单指令执行</td>
        <td>luna_scheduler_run_cmd</td>
        <td>同步执行单条 LUNA 指令并等待完成</td>
    </tr>
    <tr>
        <td rowspan="1">同步等待</td>
        <td>luna_scheduler_wait</td>
        <td>阻塞等待通道任务全部完成</td>
    </tr>
    <tr>
        <th colspan="3", style="text-align:center; font-weight:bold; background-color:lightcyan;">MTQ HAL 层 (硬件抽象接口)</th>
    </tr>
    <tr>
        <td rowspan="2">模块管理</td>
        <td>luna_mtq_init</td>
        <td>MTQ 模块全局初始化，包括中断注册与寄存器复位</td>
    </tr>
    <tr>
        <td>luna_mtq_deinit</td>
        <td>MTQ 模块全局逆初始化</td>
    </tr>
    <tr>
        <td rowspan="4">通道控制</td>
        <td>luna_mtq_setup</td>
        <td>配置指定通道的队列地址、长度及优先级</td>
    </tr>
    <tr>
        <td>luna_mtq_enable / disable</td>
        <td>使能或禁用指定通道</td>
    </tr>
     <tr>
        <td>luna_mtq_pause / continue</td>
        <td>暂停或恢复指定通道</td>
    </tr>
    <tr>
        <td>luna_mtq_clear</td>
        <td>清除指定通道的内部状态</td>
    </tr>
    <tr>
        <td rowspan="1">事件管理</td>
        <td>luna_mtq_set_event</td>
        <td>注册通道事件回调函数（如完成、超时等）</td>
    </tr>
    <tr>
        <td rowspan="2">数据交互</td>
        <td>luna_mtq_sq_push_doorbell</td>
        <td>向 SQ 提交任务并触发硬件门铃</td>
    </tr>
    <tr>
        <td>luna_mtq_cq_pop_doorbell</td>
        <td>从 CQ 获取完成信息并更新硬件读指针</td>
    </tr>
     <tr>
        <td rowspan="1">状态查询</td>
        <td>luna_mtq_get_status</td>
        <td>获取通道当前的队列指针及状态信息</td>
    </tr>
</table>


# 3 VenusA平台LUNA_MTQ API接口定义
---

## 3.1 MTQ Application 层接口

### 3.1.1 调度器初始化

该函数用于初始化调度器及其依赖的内部资源。

接口声明如下：
```c
int luna_scheduler_init(void);
```

**参数**
- 无

**返回值**
- `int`：返回0代表初始化成功，其余为错误码。

**注意：**
- 该函数内部会自动调用 `luna_mtq_init()` 进行硬件初始化。
- 必须在执行任何调度任务前调用。


### 3.1.2 调度器逆初始化

该函数用于释放调度器占用的资源，并复位相关硬件状态。

接口声明如下：
```c
void luna_scheduler_deinit(void);
```

**参数**
- 无

**返回值**
- 无

**注意：**
- 通常在系统退出或不再使用 LUNA 加速功能时调用。

### 3.1.3 静态任务流执行

该接口用于一次性提交并执行一组预定义好的任务队列。适用于任务数量和参数预先确定的场景。

接口声明如下：
```c
int luna_scheduler_run_static(uint32_t ch, luna_mtq_sq_elem_t * user_sq_addr, luna_mtq_cq_elem_t * user_cq_addr, uint32_t user_sq_length, uint32_t user_cq_length, uint32_t priority_level, uint32_t priority_weight);
```

**参数**
- `ch`: [in] 硬件通道号 (0-3)。
- `user_sq_addr`: [in] 用户定义的 SQ 任务数组首地址，需保证内存对齐。
- `user_cq_addr`: [in] 用户定义的 CQ 接收数组首地址。
- `user_sq_length`: [in] SQ 任务数组的元素个数。
- `user_cq_length`: [in] CQ 接收数组的元素个数。
- `priority_level`: [in] 通道优先级 (0-3)，0为最高优先级。
- `priority_weight`: [in] 通道调度权重 (1-15)，用于同优先级通道间的轮询权重。

**返回值**
- `int`: 返回 0 代表 API 执行成功，其余为错误。

**注意：**
- 此函数仅启动任务，不阻塞等待。若需等待完成，需配合 `luna_scheduler_wait` 使用。
- `user_sq_addr` 指向的内存需保持有效直到任务完成。
- `luna_mtq_sq_elem_t` 中的指令指向的指令内存和参数指向的参数内存需保持有效直到任务完成。
- 指令内存和参数内存可动态分配，但需保证内存WORD对齐，数据放在SRAM和PSRAM中对性能影响较大。
- `user_cq_addr` 可选传入，可用于查看执行算子耗时和定位算子执行时的错误。
- 请求队列和完成队列需要注册`luna_register_hook`来动态构建，构建逻辑参考示例。

### 3.1.4 单指令同步执行

该接口封装了任务构建、提交、启动和等待的全过程，用于执行单条 LUNA API 指令。这是一种简化模式，适用于非流水线式的简单调用。

接口声明如下：
```c
int luna_scheduler_run_cmd(uint32_t ch, const void* api, void *param);
```

**参数**
- `ch`: [in] 硬件通道号。
- `api`: [in] LUNA 算子 API 的函数地址或指令描述符地址，指明具体要执行的算子。
- `param`: [in] 算子对应的参数结构体指针，指针指向的内容将被解析为任务参数。

**返回值**
- `int`: 0 表示执行成功。

**示例代码**
```c
// 假设有一个 LUNA 算子 luna_add 和对应的参数结构体 my_params
luna_scheduler_init();
luna_scheduler_run_cmd(0, (void*)luna_add, &my_params);
luna_scheduler_deinit();
```

### 3.1.5 同步等待

阻塞当前线程，直到指定通道上的所有任务完成或发生超时/错误。

接口声明如下：
```c
int luna_scheduler_wait(uint32_t ch);
```

**参数**
- `ch`: [in] 需要等待的通道号。

**返回值**
- `0`: 任务成功完成。
- `-1`: 发生硬件错误或任务错误。
- `-2`: 等待超时。

**注意：**
- 同步等待会阻塞当前线程，多任务运行等待待改进。

## 3.2 MTQ HAL 层接口

本节介绍 `luna_mtq_math.h` 提供的接口，适用于需要精细控制队列行为的底层驱动开发。

### 3.2.1 MTQ 全局初始化

MTQ 模块的全局初始化函数，只需在系统启动时调用一次。

接口声明如下：
```c
int luna_mtq_init(void);
```

**参数**
- 无

**返回值**
- `int`：返回0代表初始化成功，其余为错误码。

### 3.2.2 MTQ 全局逆初始化

释放 MTQ 模块全局资源。

接口声明如下：
```c
void luna_mtq_deinit(void);
```

**参数**
- 无

**返回值**
- 无

### 3.2.3 通道配置 (Setup)

配置指定 MTQ 通道的物理地址及属性，必须在启用通道前调用。

接口声明如下：
```c
int luna_mtq_setup(uint32_t ch, luna_mtq_config_t *config);
```

**参数**
- `ch`: [in] 通道索引 (MTQ_CHANNEL_0 ~ MTQ_CHANNEL_3)。
- `config`: [in] 配置结构体指针，包含以下字段：
    - `sq_addr`: SQ 物理基地址。
    - `sq_length`: SQ 深度（元素个数）。
    - `cq_addr`: CQ 物理基地址。
    - `cq_length`: CQ 深度。
    - `priority_level`: 优先级 (0-3)。
    - `priority_weight`: 权重 (1-15)。
    - `timeout_threshold`: 超时阈值。
    - `almost_empty_threshold`: SQ 空闲中断阈值。

**返回值**
- `int`: 返回0代表成功。

### 3.2.4 使能通道

开启指定通道，允许硬件处理该通道上的任务。

接口声明如下：
```c
int luna_mtq_enable(uint32_t ch);
```

**参数**
- `ch`: [in] 通道号。

**返回值**
- `int`: 返回0代表成功。

### 3.2.5 禁用通道

关闭指定通道，硬件停止获取新任务。

接口声明如下：
```c
int luna_mtq_disable(uint32_t ch);
```

**参数**
- `ch`: [in] 通道号。

**返回值**
- `int`: 返回0代表成功。

### 3.2.6 暂停通道

暂时停止指定通道的调度，但不复位状态。

接口声明如下：
```c
int luna_mtq_pause(uint32_t ch);
```

**参数**
- `ch`: [in] 通道号。

**返回值**
- `int`: 返回0代表成功。

### 3.2.7 恢复通道

恢复被暂停的通道。

接口声明如下：
```c
int luna_mtq_continue(uint32_t ch);
```

**参数**
- `ch`: [in] 通道号。

**返回值**
- `int`: 返回0代表成功。

### 3.2.8 清除通道

复位指定通道的内部状态机和指针信息。

接口声明如下：
```c
int luna_mtq_clear(uint32_t ch);
```

**参数**
- `ch`: [in] 通道号。

**返回值**
- `int`: 返回0代表成功。

### 3.2.9 查询通道是否使能

查询通道的使能状态。

接口声明如下：
```c
int luna_mtq_is_enabled(uint32_t ch);
```

**参数**
- `ch`: [in] 通道号。

**返回值**
- `int`: 0表示已使能，负数表示未使能或错误。

### 3.2.10 查询通道是否暂停

查询通道的暂停状态。

接口声明如下：
```c
int luna_mtq_is_paused(uint32_t ch);
```

**参数**
- `ch`: [in] 通道号。

**返回值**
- `int`: 0表示已暂停，负数表示未暂停或错误。

### 3.2.11 注册事件回调

注册用于处理中断事件（如完成、超时、错误）的回调函数。

接口声明如下：
```c
int luna_mtq_set_event(uint32_t ch, luna_mtq_event_handler_t func, void* userdata);
```

**回调函数原型**
`typedef void (*luna_mtq_event_handler_t)(uint32_t event_type, uint32_t event_value, void* userdata);`

**事件类型 (`event_type`)**
- `MTQ_OP_DONE_EVENT`: 操作完成。
- `MTQ_OP_TIMEOUT_EVENT`: 操作执行超时。
- `MTQ_SQ_EMPTY_EVENT`: SQ 队列为空。
- `MTQ_CQ_FULL_EVENT`: CQ 队列已满。
- `MTQ_TASK_INVALID_EVENT`: 非法任务描述符。
- `MTQ_IN_MARK_DONE_ERROR_EVENT`: 内部标记错误。

### 3.2.12 提交 SQ 任务门铃 (Push Doorbell)

向硬件提交 SQ 任务。若 `sq_elem` 指针不为空，函数会将数据拷贝到硬件队列内存中，然后更新硬件的 SQ Tail 指针。

接口声明如下：
```c
int luna_mtq_sq_push_doorbell(uint32_t ch, luna_mtq_sq_elem_t *sq_elem, uint32_t sq_elem_num);
```

**参数**
- `ch`: [in] 通道号。
- `sq_elem`: [in] 待提交的任务数组指针。如果为 NULL，则仅更新 Tail 指针（假设用户已手动写入内存）。
- `sq_elem_num`: [in] 提交的任务数量。

**返回值**
- `int`: 实际成功提交的任务数量（受限于 SQ 剩余空间）。

### 3.2.13 获取 CQ 结果门铃 (Pop Doorbell)

从硬件获取 CQ 结果。硬件更新 HW Tail，软件更新 HW Head（对于 CQ 来说就是通知硬件软件已读）。此接口用于同步 CQ Head指针。

接口声明如下：
```c
int luna_mtq_cq_pop_doorbell(uint32_t ch, luna_mtq_cq_elem_t *cq_elem, uint32_t cq_elem_num);
```

**参数**
- `ch`: [in] 通道号。
- `cq_elem`: [out] 用于存储获取到的 CQ 元素的缓冲区。若为 NULL，则仅更新指针。
- `cq_elem_num`: [in] 期望获取的元素数量。

**返回值**
- `int`: 实际获取到的任务数量。

### 3.2.14 获取通道状态

获取指定通道的详细状态信息，包括队列指针位置、队列大小等。

接口声明如下：
```c
int luna_mtq_get_status(uint32_t ch, luna_mtq_status_t *status);
```

**参数**
- `ch`: [in] 通道号。
- `status`: [out] 状态结构体指针。

**返回值**
- `int`: 返回0代表成功。

# 4 附录

## 附录I

**典型调用流程 (Application模式)：**


```c

static int32_t luna_execute_cmd_hook_for_build_list(const uint32_t *api, void* param, uint32_t param_size, void* userdata) 
{
    // 1.build list.
    const void* p_memset_api = api;
    // copy param.
    void* p_param_s = g_param_addr; 
    g_param_addr += param_size;
    memcpy(p_param_s, param, param_size);
    // fix conv static param.
    if (api == luna_api_split_cnn || 
        api == luna_api_split_depthwise || 
        api == luna_api_split_pool || 
        api == luna_api_split_deconv) {
        void* p_static_param = ((luna_cnn_para_t *)param)->cnn_static_para;
        void* p_static_param_s = g_param_addr;
        g_param_addr += sizeof(luna_cnn_static_para_t);
        memcpy(p_static_param_s, p_static_param, sizeof(luna_cnn_static_para_t));
        ((volatile luna_cnn_para_t *)p_param_s)->cnn_static_para = p_static_param_s;
    }
    // mark bit31 for mtq run.
    *((volatile uint32_t *)p_param_s) |=(0x1<< 31); 

    // prepare luna sq elem.   
    luna_mtq_sq_elem_t *p_sq_elem = &(g_sq_addr_user_ch[g_submit_pos]);
    p_sq_elem->task_type = MTQ_TASK_TYPE_LUNA_TASK;
    p_sq_elem->mark_idx = MTQ_MARK_IDX_IOWR_OVER;
    p_sq_elem->blocking_type = MTQ_BLOCKING_TYPE_BLOCKING_TASK;
    p_sq_elem->reture_cq_bypass = 1; 
    p_sq_elem->op_interrupt_enable = 0;

    p_sq_elem->reserved = 0;
    p_sq_elem->op_id = g_submit_pos;
    p_sq_elem->task_base_addr.task_base_addr = (uint32_t)p_memset_api;
    p_sq_elem->task_param = (uint32_t)p_param_s;
    // clear cq.
    luna_mtq_cq_elem_t *p_cq_elem = &(g_cq_addr_user_ch[g_submit_pos]);
    memset(p_cq_elem, 0, sizeof(luna_mtq_cq_elem_t));

    g_submit_pos += 1;

    return 0;
}

static int32_t luna_conv_static_param_init(luna_layer_t *p_layer, conv_struct_t *p_conv_paras)
{
    int ret = 0;
    // conv
    memset(p_conv_paras, 0, sizeof(*p_conv_paras));
    p_conv_paras->output_c = p_layer->out_num;
    p_conv_paras->output_c = p_layer->out_channel;
    p_conv_paras->output_h = p_layer->out_height;
    p_conv_paras->output_w = p_layer->out_width;
    p_conv_paras->input_c = p_layer->in_channel;
    p_conv_paras->input_h = p_layer->in_height;
    p_conv_paras->input_w = p_layer->in_width;
    p_conv_paras->weight_h = p_layer->kernel_height;
    p_conv_paras->weight_w = p_layer->kernel_width;
    p_conv_paras->stride_h = 1;
    p_conv_paras->stride_w = 1;
    p_conv_paras->padding_h_up = 1;
    p_conv_paras->padding_h_down = 1;
    p_conv_paras->padding_w_left = 1;
    p_conv_paras->padding_w_right =  1;
    p_conv_paras->is_bias	= 1;
    p_conv_paras->is_per_chn = 0;
    p_conv_paras->ou_bits = 8;
    p_conv_paras->weight_bits = 8;
    p_conv_paras->positive_shift_type = 0;
    p_conv_paras->positive_shift_value = 0;
    p_conv_paras->negative_shift_type = 0;
    p_conv_paras->negative_shift_value = 0;
    p_conv_paras->activation_type = 0; //0--RELU, 1--PRELU//NO_ACTIVE;//
    p_conv_paras->data_mem_type = 0;
    return 0;
}

static void luna_scheduler_test_helloword_forward()
{
    int ret;
    //uint32_t submit_length = 16;
    uint32_t submit_length = 128 + rand()%128;
    uint32_t memset_size = 32;
    uint32_t max_inout_size = 32*1024;
    uint32_t max_kernel_size = 9*1024;
    uint32_t max_bias_size = 1024;
    uint32_t channel_num = 2;//SCHEDULER_CHANNEL_NUM;

    uint32_t ch = 0;
    uint32_t priority_level = 0;
    uint32_t priority_weight = 1;
    int8_t is_from_psram = rand()%2;

    char* shm_addr = luna_mem_addr();
    uint32_t shm_size = luna_mem_size();
    char* psram_addr = luna_psram_addr();
    uint32_t psram_size = luna_psram_size();
    char* p_shm = shm_addr;
    char* p_psram = psram_addr;

    luna_layer_t model_param[] = {
    	// 0
        {0, 1,8,32,32, 1,16,32,32, 16,8,3,3, 0,0,0,0},   //conv
        {0, 1,16,32,32, 1,32,32,32, 32,16,3,3, 0,0,0,0},
        
        {2, 32,32,3,3, 32,32,3,3,  32,32,3,3, 0,0,0,0}, //dma start
        {0, 1,32,32,32, 1,32,32,32, 32,32,3,3, 0,0,0,0},
        {3, 32,32,3,3, 32,32,3,3,  32,32,3,3, 0,0,0,0}, //dma wait

        {1, 1,32,32,32, 1,16,32,32,  16,32,1,1, 0,0,0,0}, //matrix
        {1, 1,16,32,32, 1,8,32,32, 8,16,1,1, 0,0,0,0},

    };

    submit_length = sizeof(model_param)/sizeof(luna_layer_t)*2;
    uint32_t *crc32_addr_sim = (uint32_t *)p_shm; p_shm += channel_num*submit_length*sizeof(uint32_t);
    uint32_t *crc32_addr_luna = (uint32_t *)p_shm; p_shm += channel_num*submit_length*sizeof(uint32_t);
    uint32_t *crc32_addr_mtq = (uint32_t *)p_shm; p_shm += channel_num*submit_length*sizeof(uint32_t);
    int8_t *p_input_addr = (int8_t *)p_shm; p_shm += channel_num*max_inout_size*sizeof(int8_t);
    int8_t *p_output_addr = (int8_t *)p_shm; p_shm += channel_num*max_inout_size*sizeof(int8_t);
    int8_t *p_kernel_addr = (int8_t *)p_shm; p_shm += channel_num*max_kernel_size*sizeof(int8_t);
    int8_t *p_kernel2_addr = (int8_t *)p_shm; p_shm += channel_num*max_kernel_size*sizeof(int8_t);
    int32_t *p_bias_addr = (int32_t *)p_shm; p_shm += channel_num*max_bias_size*sizeof(int32_t);
    assert((uintptr_t)p_shm - (uintptr_t)shm_addr <= shm_size);
    luna_mtq_sq_elem_t *sq_addr_user = 0;
    luna_mtq_cq_elem_t *cq_addr_user = 0;
    int8_t *p_param_addr = 0;
    if (is_from_psram) {
        sq_addr_user = (luna_mtq_sq_elem_t *)p_psram; p_psram += channel_num*submit_length*sizeof(luna_mtq_sq_elem_t);
        cq_addr_user = (luna_mtq_cq_elem_t *)p_psram; p_psram += channel_num*submit_length*sizeof(luna_mtq_cq_elem_t);
        p_param_addr = (int8_t *)p_psram;
    } else {
        sq_addr_user = (luna_mtq_sq_elem_t *)p_shm; p_shm += channel_num*submit_length*sizeof(luna_mtq_sq_elem_t);
        cq_addr_user = (luna_mtq_cq_elem_t *)p_shm; p_shm += channel_num*submit_length*sizeof(luna_mtq_cq_elem_t);
        p_param_addr = (int8_t *)p_shm;
    }

    for (int i = 0; i < channel_num*max_inout_size; i++) {
        p_input_addr[i] = rand()%4 - 2; // [-2,1]
        p_output_addr[i] = rand()%4 - 2; // [-2,1]
    }
    for (int i = 0; i < channel_num*max_kernel_size; i++) {
        p_kernel_addr[i] = rand()%4 - 2; // [-2,1]
    }
    for (int i = 0; i < channel_num*max_bias_size; i++) {
        p_bias_addr[i] = rand()%4 - 2; // [-2,1]
    }
    memset(crc32_addr_sim, 0, channel_num*submit_length*sizeof(uint32_t));
    memset(crc32_addr_luna, 0, channel_num*submit_length*sizeof(uint32_t));
    memset(crc32_addr_mtq, 0, channel_num*submit_length*sizeof(uint32_t));

    luna_init();
    luna_register_hook(0, 0); 
    // 1. luna run cmd.

    // 2. mtq run cmd.
    
    // 3. mtq run list.
    start_counter_riscv();
    
    // run luna for build list.
    for (ch = 0; ch < channel_num; ch++)
    {
        luna_register_hook(luna_execute_cmd_hook_for_build_list, ch);  // add hook
        
    	luna_mtq_sq_elem_t *p_sq_addr_user_ch = sq_addr_user + ch*submit_length;
    	luna_mtq_cq_elem_t *p_cq_addr_user_ch = cq_addr_user + ch*submit_length;
        uint32_t *p_crc32_ch = crc32_addr_mtq + ch*submit_length;
        int8_t *p_input_ch = p_input_addr + ch*max_inout_size;
        int8_t *p_output_ch = p_output_addr + ch*max_inout_size;
        int8_t *p_kernel_ch = p_kernel_addr + ch*max_kernel_size;
        int8_t *p_kernel2_ch = p_kernel2_addr + ch*max_kernel_size;
        int32_t *p_bias_ch = p_bias_addr + ch*max_bias_size;
        uint32_t output_size = 0;
        uint32_t dma_ch = (ch == 1)?5:0;

        memset(p_kernel2_ch, -1, max_kernel_size);

        g_sq_addr_user_ch = p_sq_addr_user_ch;
        g_cq_addr_user_ch = p_cq_addr_user_ch;
        g_submit_pos = 0;
        g_param_addr = p_param_addr;
        
        for (int32_t i = 0; i < (submit_length>>1); i++) {
            // prepare luna param.
            luna_layer_t *p_layer = &model_param[i];
            p_layer->input = p_input_ch;
            p_layer->output = p_output_ch;
            p_layer->kernel = p_kernel_ch;
            p_layer->kernel2 = p_kernel2_ch;
            p_layer->bias = p_bias_ch;
            output_size = p_layer->out_num*p_layer->out_channel*p_layer->out_height*p_layer->out_width;
            if (0 == p_layer->layer_type) {
                // conv
                conv_struct_t conv_paras;
                luna_cnn_static_para_t staitc_param;
                luna_conv_static_param_init(p_layer, &conv_paras);
                ret = luna_split_conv_para_pack(&conv_paras, &staitc_param, LUNA_CONV);
				UTEST_ASSERT(0 == ret);
                ret = luna_conv2d_i8i8o8(p_layer->input, p_layer->kernel, p_layer->bias, p_layer->output, &staitc_param);
                UTEST_ASSERT(0 == ret);
                // ret |= luna_crc32_i8iu32ou32(p_layer->output, 0, &p_crc32_ch[i],output_size*sizeof(int8_t));
                ret |= luna_vector_sum_i8o32(p_layer->output, &p_crc32_ch[i], output_size, 0);
            } else if (1 == p_layer->layer_type) { 
                // matrix 
                ret |= luna_split_mat_mul_bias_i8i8i32o8(p_layer->kernel, p_layer->input, p_layer->bias, p_layer->output, 
                    p_layer->kernel_num, p_layer->kernel_channel, p_layer->in_height*p_layer->in_width, 0);
                // ret |= luna_crc32_i8iu32ou32(p_layer->output, 0, &p_crc32_ch[i],output_size*sizeof(int8_t));
                ret |= luna_vector_sum_i8o32(p_layer->output, &p_crc32_ch[i], output_size, 0);
            } else if (2 == p_layer->layer_type) { 
                // dma start 
                ret |= luna_gpdma_start(dma_ch, p_layer->kernel2, p_layer->kernel, output_size);
                // ret |= luna_crc32_i8iu32ou32(p_layer->kernel2, 0, &p_crc32_ch[i],output_size*sizeof(int8_t));
                ret |= luna_vector_sum_i8o32(p_layer->kernel, &p_crc32_ch[i], output_size, 0);   // always ok
            } else if (3 == p_layer->layer_type) { 
                // dma wait
                ret |= luna_gpdma_wait(dma_ch);
                // ret |= luna_crc32_i8iu32ou32(p_layer->kernel2, 0, &p_crc32_ch[i],output_size*sizeof(int8_t));
                ret |= luna_vector_sum_i8o32(p_layer->kernel2, &p_crc32_ch[i], output_size, 0);
            } 
        }
        // enable done interrupt.
        p_sq_addr_user_ch[g_submit_pos-1].op_interrupt_enable = 1;
        p_param_addr += (uintptr_t)g_param_addr - (uintptr_t)p_param_addr;  // param used size.

        luna_register_hook(0, ch);  // remove hook
    }
    if (is_from_psram) {
        HAL_FlushInvalidateDCache_by_Addr(psram_addr, (uintptr_t)p_param_addr - (uintptr_t)psram_addr);
        assert((uintptr_t)p_param_addr - (uintptr_t)psram_addr <= psram_size);
    } else {
        assert((uintptr_t)p_param_addr - (uintptr_t)shm_addr <= shm_size);
    }
    
    UTEST_INFO("mtq build list counter: %d(cycles), is_from_psram = %d\n", get_counter_riscv(), is_from_psram);
    
    // mtq init.
    ret = luna_scheduler_init();
    assert(ret == 0);
	
    start_counter_riscv();
    // submit op list.
    for (ch = 0; ch < channel_num; ch++)
    {
    	luna_mtq_sq_elem_t *p_sq_addr_user_ch = sq_addr_user + ch*submit_length;
    	luna_mtq_cq_elem_t *p_cq_addr_user_ch = cq_addr_user + ch*submit_length;

        //ret = luna_scheduler_run_static(ch, p_sq_addr_user_ch, p_cq_addr_user_ch, submit_length, submit_length, 0, 1);
        ret = luna_scheduler_run_static(ch, p_sq_addr_user_ch, 0, submit_length, 0, 0, 1);
        //ret = luna_scheduler_run_dynamic(ch, p_sq_addr_user_ch, p_cq_addr_user_ch, submit_length, submit_length);
        assert(ret == 0);
        // ret = luna_scheduler_wait(ch);
        // assert(ret == 0);
    }
    // wait op list.
    for (ch = 0; ch < channel_num; ch++){
		ret = luna_scheduler_wait(ch);
		assert(ret == 0);
    }
    UTEST_INFO("mtq run list counter: %d(cycles), is_from_psram = %d\n", get_counter_riscv(), is_from_psram);

    // check result
    for (ch = 0; ch < channel_num; ch++){
        uint32_t *p_crc32_ch_ref = crc32_addr_luna + ch*submit_length;
        uint32_t *p_crc32_ch = crc32_addr_mtq + ch*submit_length;
        // check result
        for (int32_t i = 0; i < (submit_length>>1); i++) {
            if (p_crc32_ch[i] != p_crc32_ch_ref[i]) {
                UTEST_INFO("check result error, i = %d, luna = 0x%x, ref = 0x%x\n", i, p_crc32_ch[i], p_crc32_ch_ref[i]);
                UTEST_ASSERT(0);
            }
        }
    }
    // mtq deinit. 
    luna_scheduler_deinit();
}

```

## 附录II

**MTQ 关键数据结构定义：**

```c
typedef struct luna_mtq_sq_elem_t 
{
    uint32_t    task_type : 2;  // 01:luna task, 10:wait op
    uint32_t    mark_idx : 2;   // 标志位索引
    uint32_t    blocking_type : 2; // 00:阻塞, 01:非阻塞
    uint32_t    reture_cq_bypass : 1; // 1:不写回CQ
    uint32_t    op_interrupt_enable : 1; // 1:使能完成中断
    uint32_t    reserved : 8;
    uint32_t    op_id : 16;     // 用户自定义ID
    union {
        uint32_t  task_base_addr; // 任务指令地址
        uint32_t  mark_timeout_wl; // 等待超时设置
    } task_base_addr;
    uint32_t task_param;        // 任务参数指针
} luna_mtq_sq_elem_t;

typedef struct luna_mtq_cq_elem_t 
{
    uint32_t    task_type : 2;
    uint32_t    mark_idx : 2;
    uint32_t    blocking_type : 2;
    uint32_t    reture_cq_bypass : 1;
    uint32_t    op_interrupt_enable : 1;
    uint32_t    op_status : 2;      // 1:OK, 2:Done Timeout, 3:Not Done Timeout
    uint32_t    reserved : 6;
    uint32_t    op_id : 16;         // 对应SQ中的op_id
#if LUNA_MTQ_COST_CYCLE_RETURN_EN
    uint32_t    op_cost_cycle;      // 任务耗时周期数
#endif 
} luna_mtq_cq_elem_t;
```

