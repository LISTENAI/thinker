#include "service_registry.h"

#include <xtensa/xos.h>
#include <xtensa/xos_event.h>

static XosEvent s_sm_evt;
static uint32_t s_sm_bits;
static bool s_sm_is_inited = false;

void
ServiceRegistry_init(void)
{
	xos_event_create(&s_sm_evt, XOS_EVENT_BITS_ALL, 0);
	s_sm_is_inited = true;
}

void
ServiceRegistry_register(uint8_t service_id)
{
	s_sm_bits |= (1 << service_id);
}

void
ServiceRegistry_ready(uint8_t service_id)
{
	if (s_sm_is_inited) {
		xos_event_set(&s_sm_evt, (1 << service_id));
	}
}

void
ServiceRegistry_waitForAll(void)
{
	if (s_sm_is_inited) {
		xos_event_wait_all(&s_sm_evt, s_sm_bits);
	}
}
