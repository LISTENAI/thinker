#ifndef THINKER_RNN_STREAM_H
#define THINKER_RNN_STREAM_H

/* Included after the platform's API_LIB definition. Keep the sizing policy in
 * sync with graph_analysis/ops/utils/rnn_workspace.py. No global DMA-list entries
 * are consumed here: the channel is drained before using private staging slots. */
#include "core/comm/utils.h"
#include "thinker_status.h"
#if THINKER_USE_VENUS
#include "venus/luna/opi_psram_cpy.h"
#endif

#if THINKER_USE_VENUSA
#define RNN_DMA_CHANNEL 5
#else
#define RNN_DMA_CHANNEL 0
#endif

/* Venus/ARCS dma_wait_complete hangs when no transfer is in flight, so route
 * the staging DMA through busy-tracking wrappers (see comm/utils.c).  VenusA's
 * own dma_wait_complete already tracks the in-flight state with a counter. */
#if defined(THINKER_USE_VENUS) || defined(THINKER_USE_ARCS)
#define RNN_DMA_WAIT() thinker_dma_wait()
#define RNN_DMA_CPY(dst, src, size) thinker_dma_cpy_async((void *)(dst), (const void *)(src), (int32_t)(size))
#else
#define RNN_DMA_WAIT() dma_wait_complete(RNN_DMA_CHANNEL)
#define RNN_DMA_CPY(dst, src, size) dma_cpy_async(RNN_DMA_CHANNEL, (void *)(dst), (void *)(src), (int32_t)(size))
#endif

/* Matrix operand limits, in bytes. The RNN weight is the right operand on
 * Venus (transposed packed layout), and the left operand on ARCS/VenusA. */
#if THINKER_USE_VENUS
#define RNN_MATMUL_LEFT_LIMIT  (64U * 1024U)
#define RNN_MATMUL_RIGHT_LIMIT (32U * 1024U)
#elif THINKER_USE_ARCS
#define RNN_MATMUL_LEFT_LIMIT  (8U * 1024U)
#define RNN_MATMUL_RIGHT_LIMIT (16U * 1024U)
#else /* VenusA */
#define RNN_MATMUL_LEFT_LIMIT  (64U * 1024U)
#define RNN_MATMUL_RIGHT_LIMIT (64U * 1024U)
#endif

static size_t rnn_align16(size_t n) { return (n + 15U) & ~(size_t)15U; }

static size_t rnn_full_parameter_bytes(const tTensor *iw, const tTensor *hw,
                                       const tTensor *ib, const tTensor *hb) {
    return rnn_align16(getTensorDataSize(iw)) + rnn_align16(getTensorDataSize(hw)) +
           rnn_align16(getTensorDataSize(ib)) + rnn_align16(getTensorDataSize(hb));
}

static int32_t rnn_is_tile_buffer(const tTensor *buffer, const tTensor *iw,
                                  const tTensor *hw, const tTensor *ib,
                                  const tTensor *hb) {
    return buffer != NULL &&
           getTensorDataSize(buffer) < rnn_full_parameter_bytes(iw, hw, ib, hb);
}

static int32_t rnn_tile_rows(int32_t k, int32_t total_rows) {
    size_t aligned_k = ((size_t)k + 7U) & ~(size_t)7U;
    if (aligned_k == 0) return 1;
#if THINKER_USE_VENUS
    size_t limit = RNN_MATMUL_RIGHT_LIMIT;
#else
    size_t limit = RNN_MATMUL_LEFT_LIMIT;
#endif
    size_t rows = limit / aligned_k;
    if (rows == 0) rows = 1;
    if (total_rows > 0 && rows > (size_t)total_rows) rows = (size_t)total_rows;
    /* Luna matrix kernels prefer groups of four output rows. The tail is
     * handled separately by rnn_matmul. */
    if (rows >= 4) rows = (rows / 4U) * 4U;
    return rows == 0 ? 1 : (int32_t)rows;
}

static size_t rnn_slot_bytes(int32_t input_size, int32_t hidden_size,
                             int32_t gate_count, int32_t batch) {
    int32_t total_rows = gate_count * hidden_size;
    size_t input_rows = (size_t)rnn_tile_rows(input_size, total_rows);
    size_t hidden_rows = (size_t)rnn_tile_rows(hidden_size, total_rows);
    size_t input_bytes = rnn_align16(input_rows * (size_t)input_size) +
                         rnn_align16(input_rows * sizeof(int32_t));
    size_t hidden_bytes = rnn_align16(hidden_rows * (size_t)hidden_size) +
                          rnn_align16(hidden_rows * sizeof(int32_t));
    (void)batch;
    return input_bytes > hidden_bytes ? input_bytes : hidden_bytes;
}

static int32_t rnn_stage_init(const tTensor *iw, const tTensor *hw,
                              const tTensor *ib, const tTensor *hb,
                              int32_t input_size, int32_t hidden_size,
                              int32_t gate_count, int32_t batch,
                              const tTensor *workspace, size_t scratch_bytes,
                              int8_t **stage) {
    *stage = NULL;
    if (iw->mem_.type_ == 2 && hw->mem_.type_ == 2 &&
        ib->mem_.type_ == 2 && hb->mem_.type_ == 2) {
        return T_SUCCESS;
    }
    size_t offset = rnn_align16(scratch_bytes);
    size_t bytes = 2 * rnn_slot_bytes(input_size, hidden_size, gate_count, batch);
    if (workspace == NULL || workspace->dptr_ == 0 || workspace->mem_.type_ != 2 ||
        getTensorDataSize(workspace) < offset + bytes) {
        return T_ERR_NO_WORKSPACE;
    }
    *stage = (int8_t *)workspace->dptr_ + offset;
    return T_SUCCESS;
}

/* Bias and weight are separate source tensors. Only the final weight transfer
 * remains in flight on return. Venus uses [K, gates*H], so gather its columns
 * into a tightly packed [K, rows] tile without changing the resource layout. */
static void rnn_prefetch(const int8_t *weight, const int32_t *bias,
                         int32_t k, int32_t total_rows, int32_t first,
                         int32_t rows, int8_t *slot, size_t bias_offset) {
    RNN_DMA_WAIT();
    RNN_DMA_CPY(slot + bias_offset, bias + first, rows * sizeof(int32_t));
    RNN_DMA_WAIT();
#if THINKER_USE_VENUS
    for (int32_t i = 0; i < k; ++i) {
        RNN_DMA_CPY(slot + (size_t)i * rows,
                    weight + (size_t)i * total_rows + first, rows);
        if (i + 1 < k) RNN_DMA_WAIT();
    }
#else
    RNN_DMA_CPY(slot, weight + (size_t)first * k, rows * k);
#endif
}

/* All rows complete before the caller performs gates/state updates. In
 * particular, ARCS GRU can invoke this again after its full reset vector exists.
 * Drain a prefetched tile even on a kernel error before workspace reuse. */
static int32_t rnn_matmul(const int8_t *weight, const int8_t *input,
                           const int32_t *bias, int32_t *output,
                           int32_t rows, int32_t k, int32_t batch,
                           int8_t *stage, int32_t input_size,
                           int32_t hidden_size, int32_t gate_count) {
    int32_t tile_rows = rnn_tile_rows(k, rows);
    size_t slot_bytes = rnn_slot_bytes(input_size, hidden_size, gate_count, batch);
    size_t bias_offset = rnn_align16((size_t)tile_rows * (size_t)k);
    if (stage == NULL) {
#if THINKER_USE_VENUS
        /* Local parameters still use tiling to respect Luna's matrix limits. */
        tile_rows = 32;
#else
        return API_LIB(split_mat_mul_bias_i8i8i32o32)(weight, input, bias,
                                                     output, rows, k, batch, 0);
#endif
    }
    int32_t first_rows = rows < tile_rows ? rows : tile_rows;
    if (stage != NULL)
        rnn_prefetch(weight, bias, k, rows, 0, first_rows, stage, bias_offset);
    for (int32_t first = 0, tile = 0; first < rows; first += tile_rows, ++tile) {
        int32_t count = rows - first < tile_rows ? rows - first : tile_rows;
        int8_t *slot = stage == NULL ? NULL : stage + (tile & 1) * slot_bytes;
        if (stage != NULL) {
            RNN_DMA_WAIT();
            int32_t next = first + count;
            if (next < rows) {
                int32_t next_rows = rows - next < tile_rows ? rows - next : tile_rows;
                rnn_prefetch(weight, bias, k, rows, next, next_rows,
                             stage + ((tile + 1) & 1) * slot_bytes, bias_offset);
            }
        }
        int32_t ret;
#if THINKER_USE_VENUS
        const int8_t *w = slot == NULL ? weight + first : slot;
        const int32_t *b = slot == NULL ? bias + first : (int32_t *)(slot + bias_offset);
        int32_t stride = slot == NULL ? rows : count;
        /* K > 8192 cannot fit even the minimum four-column Luna tile. */
        if (((k + 7) & ~7) > 8192) {
            for (int32_t j = 0; j < count; ++j) {
                int64_t sum = 0;
                for (int32_t i = 0; i < k; ++i)
                    sum += (int32_t)input[i] * w[(size_t)i * stride + j];
                output[first + j] = SATURATE_32BITS(sum);
            }
            ret = T_SUCCESS;
        } else {
#if THINKER_USE_VENUS
            int32_t max_rows = RNN_MATMUL_RIGHT_LIMIT /
                               (int32_t)(((k + 7) & ~7)) / 4 * 4;
#else
            int32_t max_rows = RNN_MATMUL_LEFT_LIMIT /
                               (int32_t)(((k + 7) & ~7)) / 4 * 4;
#endif
            ret = T_SUCCESS;
            for (int32_t j = 0; j < count && ret == T_SUCCESS; j += max_rows) {
                int32_t n = count - j < max_rows ? count - j : max_rows;
                ret = API_LIB(mat_mul_inv_q7_int32)(input, w + j, output + first + j,
                                                   1, k, n, k, stride, n, 0);
            }
        }
        if (ret == T_SUCCESS)
            ret = API_LIB(add_q31_int32)(output + first, b, output + first, count, 0);
#else
        ret = API_LIB(split_mat_mul_bias_i8i8i32o32)(slot, input,
                    (int32_t *)(slot + bias_offset), output + (size_t)first * batch,
                    count, k, batch, 0);
#endif
        if (ret != T_SUCCESS) {
            if (stage != NULL) RNN_DMA_WAIT();
            return ret;
        }
    }
    if (stage != NULL) RNN_DMA_WAIT();
    return T_SUCCESS;
}

#endif
