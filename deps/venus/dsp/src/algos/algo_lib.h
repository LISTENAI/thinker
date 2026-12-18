#ifndef __CSK_ALGORITHM_HEADER__
#define __CSK_ALGORITHM_HEADER__

#include "appinc.h"

typedef enum {
	e_wake_none,
	e_wake_ch1,
	e_wake_ch2
} wake_channel_e;
typedef enum {
	e_stage_main,
	e_stage_esr
} wake_stage_e;

extern void sys_init(void);

#endif
