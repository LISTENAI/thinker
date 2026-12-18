/*
 * SPDX-FileCopyrightText: 2023 Listenai (Shenzhen) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef __RSA_GEN_H__
#define __RSA_GEN_H__

#include "rsa_common.h"

/**
 * This function generates public and private keys, then stores them in the structures you
 * provide pointers to. The 3rd argument should be the text PRIME_SOURCE_FILE to have it use
 * the location specified above in this header.
*/
void rsa_gen_keys(struct public_key_class *pub, struct private_key_class *priv, char *PRIME_SOURCE_FILE);

#endif //__RSA_GEN__
