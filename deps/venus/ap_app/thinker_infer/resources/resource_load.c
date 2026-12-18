/*
 * Copyright (c) 2023 Anhui Listenai Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "resource_load.h"

#include <zephyr/types.h>
#include <zephyr/devicetree.h>

#include <listenai/app-res.h>

#include "comp_res_gcl.h"
#include "csk_malloc.h"

#define COMPONENTS_RESOURCE_ITEMS_MAX (16)

int components_resource_load(void)
{
	gcl_comp_res_mgr_ipc_t *res_mgr;
	uint32_t res_mgr_size;

	res_mgr_size = sizeof(gcl_comp_res_mgr_ipc_t) +
		       sizeof(gcl_comp_res_mgr_item_ipc_t) * COMPONENTS_RESOURCE_ITEMS_MAX;
	res_mgr = csk_malloc(res_mgr_size);
	res_mgr->number = 0;

#if defined(CONFIG_CAPABILITY_THINKER)
	res_mgr->item[res_mgr->number].res_type = COMP_RES_GCL_IPC_THINKER_MODEL;
	res_mgr->item[res_mgr->number].res_addr = APP_RES_DT_ADDR(thinker_model);
	res_mgr->item[res_mgr->number].res_size = APP_RES_DT_SIZE(thinker_model);
	res_mgr->number++;

	/* Register input_data so CP can access it */
	res_mgr->item[res_mgr->number].res_type = 91;  /* THINKER_INPUT */
	res_mgr->item[res_mgr->number].res_addr = APP_RES_DT_ADDR(input_data);
	res_mgr->item[res_mgr->number].res_size = APP_RES_DT_SIZE(input_data);
	res_mgr->number++;
#endif /* CONFIG_CAPABILITY_THINKER */

	gcl_comps_res_load(res_mgr);
	csk_free(res_mgr);

	return 0;
}
