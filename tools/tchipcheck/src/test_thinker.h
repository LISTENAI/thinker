#ifndef TEST_THINKER_H
#define TEST_THINKER_H

#include <stdint.h>

int thinker_generic_test(const char *name, int8_t *model_addr,
                         uint64_t model_size, const int8_t *input_addr,
                         uint64_t input_size, int32_t loop_count);

#endif
