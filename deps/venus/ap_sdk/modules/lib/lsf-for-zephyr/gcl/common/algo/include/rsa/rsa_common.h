/*
 * SPDX-FileCopyrightText: 2023 Listenai (Shenzhen) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef __RSA_COMMON_H__
#define __RSA_COMMON_H__

#include <stdint.h>

struct public_key_class {
	long long modulus;
	long long exponent;
};

struct private_key_class {
	long long modulus;
	long long exponent;
};

#define RAND_LEN (8)
#define MAX_BUFF (10)

long long modmult(long long a, long long b, long long mod);
long long rsa_modExp(long long b, long long e, long long m);

#endif //__RSA_COMMON__