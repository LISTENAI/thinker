#pragma once

#include "thinker_type.h"

#include <zephyr/sys/util_macro.h>
#include <zephyr/toolchain.h>
#include <zephyr/types.h>

#define THINKER_CB_EVENT_STARTED	BIT(0)
#define THINKER_CB_EVENT_STOPPED	BIT(1)
#define THINKER_CB_EVENT_OUTPUT		BIT(2)
#define THINKER_CB_EVENT_MODEL_LOADED	BIT(3)
#define THINKER_CB_EVENT_MODEL_UNLOADED BIT(4)

typedef void (*thinker_cb_event_t)(uint32_t event, void *data, size_t len, void *priv);

int thinker_gcl_init(void);
int thinker_gcl_deinit(void);
int thinker_gcl_prepare(void);
int thinker_gcl_reset(void);
int thinker_gcl_engine_start(void);
int thinker_gcl_engine_stop(void);
int thinker_gcl_model_load(const void *model, uint32_t model_size);
int thinker_gcl_model_unload(void);
int thinker_gcl_forward(const tData *inputs, uint32_t input_cnt, uint32_t flags);
int thinker_gcl_add_callback(uint32_t events, thinker_cb_event_t cb, void *priv);
int thinker_gcl_remove_callback(thinker_cb_event_t cb);
