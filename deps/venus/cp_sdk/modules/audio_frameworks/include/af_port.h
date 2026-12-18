/*
 * Project:      audio frameworks
 */

#ifndef __AF_PORT_H
#define __AF_PORT_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include <stdbool.h>

#include "audio_stream.h"

int AF_Port_GetEchoType();

int AF_Port_GetInFrameSampleCount();

AudioStreamHandle AF_Port_GetInputStream(void);

AudioStreamHandle AF_Port_GetEchoStream(void);

// AudioInDevice------------------------------------------------------------

int AF_Port_AudioInDeivce_NotifyNewData(bool inISRContext);

int AF_Port_AudioInDeivce_NotifyError(void);

// int AF_AudioInDeivce_DataReady_ISRCallback(void);

// AudioInDevice------------------------------------------------------------
int AF_Port_AudioOutDeivce_NotifyDataSent(bool inISRContext);

int AF_Port_AudioOutDeivce_NotifyError(void);

// int AF_AudioOutDeivce_DataSent_ISRCallback(void);

#endif /* __AF_PORT_H */
