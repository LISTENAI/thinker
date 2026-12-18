/*
 * SPDX-FileCopyrightText: 2023 Listenai (Shenzhen) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef __RSA_DECRYPT_H__
#define __RSA_DECRYPT_H__

#include <stdint.h>
#include "rsa_common.h"

/**
 * This function will decrypt the data pointed to by message. It returns a pointer to a heap
 * array containing the decrypted data, or NULL upon failure. This pointer should be freed when
 * you are finished. The variable message_size is the size in bytes of the encrypted message.
 * The decrypted data will be 1/8th the size of the encrypted data.
 * 
*/

char *rsa_decrypt(const long long *message, int message_size, const struct private_key_class *pub);
void get_authcode(void **authcode, int *size_byte);
int check_authcode(void *encryptcode, int size_byte);

#endif //__RSA_DECRYPT__
