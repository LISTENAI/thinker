#include "dt_sdk_version.h"
#include "zephyr/init.h"
#include "zephyr/kernel.h"

int sdkinfo_banner(void)
{
	printk("*** Duomotai SDK Version: %s build: %s ***\n", DT_SDK_VERSION_STRING, DT_SDK_GIT_COMMIT_STRING);
	return 0;
}

SYS_INIT(sdkinfo_banner, APPLICATION, CONFIG_APPLICATION_INIT_PRIORITY);
