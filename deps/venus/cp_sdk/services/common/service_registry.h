#pragma once

#include <stdint.h>

void ServiceRegistry_init(void);

void ServiceRegistry_register(uint8_t service_id);

void ServiceRegistry_ready(uint8_t service_id);

void ServiceRegistry_waitForAll(void);
