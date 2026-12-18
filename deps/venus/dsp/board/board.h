#ifndef __BORAD_H_
#define __BORAD_H_

#define FREQ_25MHZ 25000000
#define FREQ_30MHZ 30000000

#include "autoconf.h"
#include "camera_conifg.h"



#define ALIGN_4BYTES(n) (((n) + 3) & ~0x3UL)
#define ALIGN_32BYTES(n) (((n) + 31) & ~0x1FUL)

#define IS_4B_ALIGNED(p) (!((uint32_t)p & 0x3UL))
#define IS_32B_ALIGNED(p) (!((uint32_t)p & 0x1FUL))

#ifndef ARRAY_COUNT
#define ARRAY_COUNT(a) (sizeof(a) / sizeof((a)[0]))
#endif

#ifndef GPIO_BIT
    #define STRCAT(a, b) a##b
    #define XSTRCAT(a, b) STRCAT(a, b)
    #define GPIO_BIT(N) XSTRCAT(CSK_GPIO_PIN, N)
#endif

#ifndef CSK_IOMUX_FUNC_ALTER20
#define CSK_IOMUX_FUNC_ALTER20 (20U)
#endif

#if CONFIG_SPEAK_PA_CTRL_PA18
    #define SPEAK_CTRL_EN_PAD_GRP          CSK_IOMUX_PAD_A
    #define SPEAK_CTRL_EN_PIN              18 // GPIOPA18, f0
    #define SPEAK_CTRL_EN_FUNC             CSK_IOMUX_FUNC_DEFAULT
#elif CONFIG_SPEAK_PA_CTRL_PA2
    #define SPEAK_CTRL_EN_PAD_GRP          CSK_IOMUX_PAD_A
    #define SPEAK_CTRL_EN_PIN              2 // GPIOPA2, f0
    #define SPEAK_CTRL_EN_FUNC             CSK_IOMUX_FUNC_DEFAULT
#elif CONFIG_SPEAK_PA_CTRL_PB5
    #define SPEAK_CTRL_EN_PAD_GRP          CSK_IOMUX_PAD_B
    #define SPEAK_CTRL_EN_PIN              5 // GPIOPB5, f0
    #define SPEAK_CTRL_EN_FUNC             CSK_IOMUX_FUNC_DEFAULT
#else
    #error "Please select correct PA pin."
#endif

#endif
