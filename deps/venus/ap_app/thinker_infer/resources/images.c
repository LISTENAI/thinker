/*
 * Copyright (c) 2023 Anhui Listenai Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <listenai/app-res.h>

APP_RES_DECLARE(venus_cp) = {
#include "venus_cp.inc"
};

#if defined(CONFIG_CAPABILITY_THINKER)
APP_RES_DECLARE(thinker_model) = {
#include "thinker_model.inc"
};
#endif /* CONFIG_CAPABILITY_THINKER */
