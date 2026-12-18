/*
 * SPDX-FileCopyrightText: 2023 Listenai (Shenzhen) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef __RSA_ENCRYPT_H__
#define __RSA_ENCRYPT_H__

#include "rsa_common.h"

/**
 * This function will encrypt the data pointed to by message. It returns a pointer to a heap
 * array containing the encrypted data, or NULL upon failure. This pointer should be freed when
 * you are finished. The encrypted data will be 8 times as large as the original data.
*/
long long *rsa_encrypt(const char *message, const int message_size,
	const struct public_key_class *pub);
int process_authcode(void *authcode, int authcode_size_byte, void **encryptcode,
	int *encryptcode_size_byte);

#endif //__RSA_ENCRYPT__
