#pragma once

#include "gcs_hsd_service.h"

int gcs_hsd_webusb_prepare(void);

void gcs_hsd_webusb_cleanup(void);

void gcs_hsd_webusb_feed(const uint8_t *img);

void gcs_hsd_webusb_report(const struct hsd_gcs_info *info);
