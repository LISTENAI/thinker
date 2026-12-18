/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "res_preload_flow.h"
#include "comm_service.h"

void res_preload_flow_set_mode(uint8_t mode)
{
	algo_service_preload_mode_set(mode);
}


void res_preload_flow_init(void)
{
	comm_service_init();
}
