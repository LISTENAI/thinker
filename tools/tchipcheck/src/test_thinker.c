#include <string.h>
#include <stdlib.h>
#include <stdio.h>

#include "core_feature_base.h"
#include "cache.h"
#include "ClockManager.h"
#include "thinker.h"
#include "thinker_status.h"
#include "thinker_crc.h"
#include "log_print.h"
#include "test_thinker.h"
#ifdef THINKER_USE_VENUSA
#include "luna_misc_math.h"
#endif

#define ALIGN16(n) (((n) + 15U) & ~15U)

static void flush_cache_region(const void *pointer, uint32_t size)
{
    if (pointer == NULL || size == 0U) {
        return;
    }

    uintptr_t start = (uintptr_t)pointer;
    uintptr_t aligned_start =
        start & ~(uintptr_t)(HAL_DCACHE_CFG_LINE_SIZE - 1U);
    uintptr_t aligned_end =
        (start + size + HAL_DCACHE_CFG_LINE_SIZE - 1U) &
        ~(uintptr_t)(HAL_DCACHE_CFG_LINE_SIZE - 1U);
    HAL_FlushDCache_by_Addr((uint32_t *)aligned_start,
                            (uint32_t)(aligned_end - aligned_start));
}

static uint64_t g_last_counter = 0;

void start_counter_riscv()
{
    g_last_counter = __get_rv_cycle();
}

uint32_t get_counter_riscv()
{
    return __get_rv_cycle() - g_last_counter;
}

#define START_COUNTER()   start_counter_riscv()
#define GET_COUNTER()     get_counter_riscv()

#define PSRAM_SIZE  (8 * 1024 * 1024)
#define SHARE_SIZE  (384 * 1024)
#define MAX_MOSS_CASES 8
#define DTYPE_SIZE(dtype) ((uint32_t)((dtype) & 0xFU))

#ifdef THINKER_USE_VENUSA
int8_t *g_psram_buf = (int8_t *)0x38000000;
int8_t *g_share_buf = (int8_t *)0x20020000;
int8_t *g_model_buf = (int8_t *)0x38000000;
#else
int8_t *g_psram_buf = (int8_t *)0x28000000;
int8_t *g_share_buf = (int8_t *)0x20050000;
int8_t *g_model_buf = (int8_t *)0x28800000;
#endif

int8_t leaky_array[4];

typedef struct {
    int8_t *res_buf;
    uint64_t res_size;
} moss_loaded_resource_t;

static uint32_t align64_u32(uint32_t value)
{
    return (value + 63U) & ~63U;
}

static int32_t alloc_runtime_memory(tMemory *memory_list, int32_t num_memory,
                                    int32_t *use_psram_size,
                                    int32_t *use_share_size)
{
    for (int32_t i = 0; i < num_memory; i++) {
        uint32_t mem_size = memory_list[i].size_;
        if (memory_list[i].dptr_ != 0) {
            continue;
        }

        if (memory_list[i].dev_type_ == 1 || memory_list[i].dev_type_ == 3) {
            uint32_t aligned = align64_u32(mem_size);
            if ((uint32_t)(*use_psram_size) + aligned > PSRAM_SIZE) {
                printf("[multi_moss] psram not enough: need=%lu used=%ld limit=%lu\n",
                       (unsigned long)aligned, (long)*use_psram_size,
                       (unsigned long)PSRAM_SIZE);
                return T_ERR_NO_WORKSPACE;
            }
            memory_list[i].dptr_ =
                (addr_type)(uintptr_t)(g_psram_buf + *use_psram_size);
            *use_psram_size += aligned;
        } else if (memory_list[i].dev_type_ == 2) {
            uint32_t aligned = align64_u32(mem_size);
            if ((uint32_t)(*use_share_size) + aligned > SHARE_SIZE) {
                printf("[multi_moss] share not enough: need=%lu used=%ld limit=%lu\n",
                       (unsigned long)aligned, (long)*use_share_size,
                       (unsigned long)SHARE_SIZE);
                return T_ERR_NO_WORKSPACE;
            }
            memory_list[i].dptr_ =
                (addr_type)(uintptr_t)(g_share_buf + *use_share_size);
            *use_share_size += aligned;
        }
    }

    return T_SUCCESS;
}

int thinker_generic_test(const char *name, int8_t *model_addr,
                         uint64_t model_size, const int8_t *input_addr,
                         uint64_t input_size, int32_t loop_count)
{
    const char *tag = name ? name : "generic";
    tStatus ret = T_SUCCESS;

    if (model_addr == NULL || model_size == 0 || input_addr == NULL ||
        input_size == 0 || loop_count <= 0) {
        printf("[%s] invalid parameters\n", tag);
        return T_ERR_INVALID_PARA;
    }

    memset(g_psram_buf, 0, PSRAM_SIZE);
    memset(g_share_buf, 0, SHARE_SIZE);
    flush_cache_region(g_share_buf, SHARE_SIZE);

    uint32_t aligned = align64_u32((uint32_t)model_size);
    if (aligned > PSRAM_SIZE) {
        printf("[%s] model too large: size=%llu limit=%lu\n", tag,
               (unsigned long long)model_size, (unsigned long)PSRAM_SIZE);
        return T_ERR_NO_WORKSPACE;
    }
    /* Load the model from flash into PSRAM. */
    memcpy(g_model_buf, model_addr, (size_t)model_size);
    printf("[%s] memcpy head=%02x%02x%02x%02x%02x%02x%02x%02x\n", tag,
           ((uint8_t*)g_model_buf)[0], ((uint8_t*)g_model_buf)[1], ((uint8_t*)g_model_buf)[2], ((uint8_t*)g_model_buf)[3],
           ((uint8_t*)g_model_buf)[4], ((uint8_t*)g_model_buf)[5], ((uint8_t*)g_model_buf)[6], ((uint8_t*)g_model_buf)[7]);
    /* Flush the model out of D-cache so the runtime's weight DMA reads
       the fresh PSRAM contents instead of stale cache lines. */
    flush_cache_region(g_model_buf, (uint32_t)aligned);
    /* The zeroed workspace may also be consumed via DMA; flush it as well. */
    flush_cache_region(g_model_buf + aligned, PSRAM_SIZE - aligned);

#ifdef THINKER_USE_VENUSA
    /* The model sits at the start of the pool; the runtime workspace is
     * allocated after it (matching the original venusa layout). */
    int32_t use_psram_size = (int32_t)aligned;
#else
    /* Model lives in its own buffer after the 8MB workspace pool. */
    int32_t use_psram_size = 0;
#endif
    int32_t use_share_size = 0;

    int32_t num_memory = 0;
    tMemory memory_list[8];
    memset(memory_list, 0, sizeof(memory_list));

    ret = tGetMemoryPlan(memory_list, &num_memory, g_model_buf, model_size);
    if (ret != T_SUCCESS) {
        printf("[%s] tGetMemoryPlan ret=%d\n", tag, ret);
        return ret;
    }

    ret = alloc_runtime_memory(memory_list, num_memory, &use_psram_size,
                               &use_share_size);
    if (ret != T_SUCCESS) {
        return ret;
    }

    for (int32_t i = 0; i < num_memory; i++) {
        printf("[%s] memory[%ld] size=%lu dev=%u mem=%u dptr=%p\n", tag,
               (long)i, (unsigned long)memory_list[i].size_,
               memory_list[i].dev_type_, memory_list[i].mem_type_,
               (void *)(uintptr_t)memory_list[i].dptr_);
    }

    tModelHandle model_hdl = 0;
    ret = tModelInit(&model_hdl, g_model_buf, model_size, memory_list,
                     num_memory);
    if (ret != T_SUCCESS) {
        printf("[%s] tModelInit ret=%d\n", tag, ret);
        return ret;
    }

    tExecHandle hdl = 0;
    ret = tCreateExecutor(model_hdl, &hdl, memory_list, num_memory);
    if (ret != T_SUCCESS) {
        printf("[%s] tCreateExecutor ret=%d\n", tag, ret);
        tModelFini(model_hdl);
        return ret;
    }

    /* Inputs are packed into one contiguous block, each tensor 16-byte
     * aligned, in model input order. Derive per-input pointers from the
     * runtime input metadata (dtype + shape give the byte size). */
    uint32_t input_count = tGetInputCount(model_hdl);
    uint32_t offset = 0;
    for (uint32_t i = 0; i < input_count; i++) {
        tData input;
        ret = tGetInputInfo(hdl, i, &input);
        if (ret != T_SUCCESS) {
            printf("[%s] tGetInputInfo[%lu] ret=%d\n", tag, (unsigned long)i,
                   ret);
            goto fail_executor;
        }

        uint32_t input_bytes = DTYPE_SIZE(input.dtype_);
        for (uint32_t j = 0; j < input.shape_.ndim_; j++) {
            input_bytes *= input.shape_.dims_[j];
        }

        uint32_t cur = ALIGN16(offset);
        if ((uint64_t)cur + input_bytes > input_size) {
            printf("[%s] input[%lu] out of block: off=%lu bytes=%lu total=%llu\n",
                   tag, (unsigned long)i, (unsigned long)cur,
                   (unsigned long)input_bytes,
                   (unsigned long long)input_size);
            ret = T_ERR_INVALID_PARA;
            goto fail_executor;
        }

        printf("[%s] input[%lu] addr=%p tensor_bytes=%lu\n", tag,
               (unsigned long)i, (const void *)(input_addr + cur),
               (unsigned long)input_bytes);

        input.dptr_ = (void *)(input_addr + cur);
        ret = tSetInput(hdl, i, &input);
        if (ret != T_SUCCESS) {
            printf("[%s] tSetInput[%lu] ret=%d\n", tag, (unsigned long)i, ret);
            goto fail_executor;
        }
        offset = cur + input_bytes;
    }

    for (int32_t i = 0; i < loop_count; i++) {
        uint64_t forward_start = SysTimer_GetLoadValue();
        ret = tForward(hdl);
        uint64_t forward_end = SysTimer_GetLoadValue();
        if (ret != T_SUCCESS) {
            printf("[%s] tForward ret=%d\n", tag, ret);
            goto fail_executor;
        }
#ifdef THINKER_USE_VENUSA
        /* venusa 的 CRM_GetMtimeFreq() 返回实际频率的 2 倍（500kHz），
           MTIMER 实际为 1MHz；与 venusa systick.c 硬编码 1000 ticks/ms 一致。 */
        uint64_t mtime_freq = 1000000ULL;
#else
        uint64_t mtime_freq = CRM_GetMtimeFreq();
#endif
        uint64_t forward_ticks = forward_end - forward_start;
        uint64_t forward_ms = forward_ticks * 1000ULL / mtime_freq;
        uint64_t forward_frac = (forward_ticks * 1000ULL % mtime_freq) * 100ULL /
                                mtime_freq;
        printf("tForward cost: %llu.%02llu ms\n",
               (unsigned long long)forward_ms,
               (unsigned long long)forward_frac);
    }

    int32_t output_count = tGetOutputCount(model_hdl);
    for (int32_t j = 0; j < output_count; j++) {
        tData output;
        tStatus out_ret = tGetOutput(hdl, j, &output);
        if (out_ret != T_SUCCESS) {
            printf("[%s] tGetOutput[%ld] ret=%d\n", tag, (long)j, out_ret);
            continue;
        }
        printf("[%s] output[%ld] data=%p dtype=0x%x ndim=%lu\n", tag, (long)j,
               output.dptr_, output.dtype_, (unsigned long)output.shape_.ndim_);

        uint32_t data_size = (output.dtype_ & 0xFFU);
        for (uint32_t d = 0; d < output.shape_.ndim_; d++) {
            data_size *= output.shape_.dims_[d];
        }
#ifdef THINKER_USE_VENUSA
        if (((uint32_t)(uintptr_t)output.dptr_ & 0x38000000U) == 0x38000000U) {
            HAL_FlushInvalidateDCache_by_Addr((uint32_t *)output.dptr_,
                                              data_size);
        }
#else
        if (((uint32_t)(uintptr_t)output.dptr_ & 0x28000000U) == 0x28000000U) {
            HAL_FlushDCache_by_Addr((uint32_t *)output.dptr_, data_size);
        }
#endif
        int32_t result_crc =
            crc32_calc((const uint8_t *)output.dptr_, data_size);
        printf("crc32_calc = 0x%08x, name = %s\n", result_crc,
               tGetOutputName(model_hdl, j));
    }

#ifdef THINKER_USE_VENUSA
    printf("[%s] test_venusa forward success\n", tag);
#else
    printf("[%s] test_arcs forward success\n", tag);
#endif
    tReleaseExecutor(hdl);
    tModelFini(model_hdl);
    return T_SUCCESS;

fail_executor:
    tReleaseExecutor(hdl);
    tModelFini(model_hdl);
    return ret;
}
