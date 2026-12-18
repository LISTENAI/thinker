#ifndef CAMERA_CONFIG_H_
#define CAMERA_CONFIG_H_


#define CAMERA_LS001_VSYNC_AS_CS 1
#define CAMERA_BF30A2_VSYNC_AS_CS 0

#if(CAMERA_LS001_VSYNC_AS_CS == 1)
#define CAMERA_LS001_NO_SPI_CS 0
#define CAMERA_LS001_NO_FRAME_FORMAT 1
#else
#define CAMERA_LS001_NO_SPI_CS 1
#define CAMERA_LS001_NO_FRAME_FORMAT 0
#endif

#if (CAMERA_BF30A2_VSYNC_AS_CS == 1)
#define CAMERA_BF30A2_NO_SPI_CS 0
#define CAMERA_BF30A2_NO_FRAME_FORMAT 1

#else
#define CAMERA_BF30A2_NO_SPI_CS 1
#define CAMERA_BF30A2_NO_FRAME_FORMAT 0
#endif


#define CAMERA_LS001_SPI_BUS_SPEED FREQ_25MHZ
#define CAMERA_BF30A2_SPI_BUS_SPEED FREQ_30MHZ


#define GPIO_GRP_CSK_IOMUX_PAD_A	(void *)GPIOA()
#define GPIO_GRP_CSK_IOMUX_PAD_B	(void *)GPIOB()
#define RES_GPIO_GRP(X) GPIO_GRP_##X


#define SPI_DATA_BITS               32
#define SPI_BIT_ORDER               CSK_SPI_LSB_MSB
#define SPI_CPOL_CPHA               CSK_SPI_CPOL0_CPHA0

#define SPI0_PAD_GRP                CSK_IOMUX_PAD_A
#define SPI0_PAD_GRP_RES            RES_GPIO_GRP(CSK_IOMUX_PAD_A)

// 修改 SPI0 CS 引脚,需要同步修改 SPI0_CS_PIN_REG
#define SPI0_CS_PIN                 16 // PA16, f0
#define SPI0_CS_PIN_REG(iom, reg) (iom->REG_PAD_GPIOA_16.bit.PAD_GPIOA_16_##reg)

#define SPI1_PAD_GRP                CSK_IOMUX_PAD_A
#define SPI1_PAD_GRP_RES            RES_GPIO_GRP(CSK_IOMUX_PAD_A)
#define SPI1_CLK_PIN                8  // PA8, f7
#define SPI1_MOSI_PIN               7  // PA7, f7

// 修改 SPI1 CS 引脚,需要同步修改 SPI1_CS_PIN_REG
#define SPI1_CS_PIN                 9  // PA9, f7 (NOT connected)
#define SPI1_CS_PIN_REG(iom, reg) (iom->REG_PAD_GPIOA_09.bit.PAD_GPIOA_09_##reg)

#define I2C_DEV_ADDR (0x6E)
#define I2C_DRV_USED 1
#define I2C1_FUNC                   CSK_IOMUX_FUNC_ALTER9
#define I2C1_PAD_GRP                CSK_IOMUX_PAD_B
#define I2C1_PAD_GRP_RES            RES_GPIO_GRP(CSK_IOMUX_PAD_B)
#define I2C1_SCL_PIN                3   // PB3, f9
#define I2C1_SDA_PIN                2   // PB2, f9

#define CAM_LED_EN_PAD_GRP          CSK_IOMUX_PAD_A
#define CAM_SEN_LED_EN_PAD_RES      RES_GPIO_GRP(CSK_IOMUX_PAD_A)
#define CAM_SEN_LED_EN_PIN          20 // GPIOA20, f0
#define CAM_LED_EN_FUNC             CSK_IOMUX_FUNC_DEFAULT

#if CONFIG_SCANPEN_CAMERA_HAS_POWER
    #define CAM_SEN_PWR_EN_PAD_GRP      CSK_IOMUX_PAD_A
    #define CAM_SEN_PWR_EN_PAD_RES      RES_GPIO_GRP(CSK_IOMUX_PAD_A)
    #define CAM_SEN_PWR_EN_PIN          14  // PA19, f0
    #define CAM_SEN_PWR_EN_FUNC         CSK_IOMUX_FUNC_ALTER1
#endif

#define CAM_SEN_CLK_PAD_GRP         CSK_IOMUX_PAD_A
#define CAM_SEN_CLK_PAD_GRP_RES     RES_GPIO_GRP(CSK_IOMUX_PAD_A)
#define CAM_SEN_CLK_PIN             11  // PA11, f20
#define CAM_SEN_CLK_FUNC            CSK_IOMUX_FUNC_ALTER20

#define SCAN_KEY_PAD_GRP            CSK_IOMUX_PAD_B
#define SCAN_KEY_PAD_GRP_RES        RES_GPIO_GRP(CSK_IOMUX_PAD_B)
#define SCAN_KEY_PIN                5 // GPIOB5, f1
#define SCAN_KEY_FUNC               CSK_IOMUX_FUNC_ALTER1

#define CAM_PWDN_KEY_PAD_GRP        CSK_IOMUX_PAD_A
#define CAM_PWDN_KEY_PAD_RES        RES_GPIO_GRP(CSK_IOMUX_PAD_A)
#define CAM_PWDN_KEY_PIN            12 // GPIOA12, f1 (NOT f0!!)
#define CAM_PWDN_KEY_FUNC           CSK_IOMUX_FUNC_ALTER1

#define CAM_LED_ON 1
#define CAM_LED_OFF 0

#endif

