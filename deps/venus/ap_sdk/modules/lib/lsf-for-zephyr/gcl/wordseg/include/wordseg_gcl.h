/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include "wordseg_type.h"

#define WORDSEG_TOKEN_MAX_LEN	(128) /* 每个分词最大字节数 */

/**
 * @brief 词典类型
 */
typedef enum
{
	__LEX_CJK_WORDS__ = 0,		/* CJK */
	__LEX_CN_CHAR__,		/* 汉字表（含词频，覆盖6500一二级）p_characters */
	__LEX_TY_CN_WORDS__,		/* 汉语词表 p_words */
	__LEX_TY_EN_WORDS__,		/* 单词信息表 p_english_words */
	__LEX_PUNCTUATION__,		/* 标点符号 */
	__LEX_CN_EN_END__,		/* 中英文分词词典结束标记 */
	__LEX_TY_EN_ABBREVIATION__, 	/* 英语常用缩写表，用于TTS发音需求(按照字母发音） */
	__LEX_KOREAN_CHAR__,		/* 韩语字 */
	__LEX_KOREAN_WORDS__,		/* 韩语词组 */
	__LEX_JAPANESR_CHAR__,		/* 日语字 */
	__LEX_JAPANESR_WORDS__, 	/* 日语词组 */
	__LEX_SPANISH_CHAR__,		/* 西班牙语字符 */
	__LEX_SPANISH_WORDS__,		/* 西班牙语词组等 */
	__LEX_RUSSIAN_CHAR__,		/* 俄语字符 */
	__LEX_RUSSIAN_WORDS__,		/* 俄语词组 */
	__LEX_CORNERMARK__,		//角标处理符号集

	/*
	 * !!!!! 以下均为各不同功能的词典，针对 lex 中含有 "\t" 隔开的含原文和纠正文本的，需要放在这里 !!!!!
	 */
	__LEX_OTHER_DIC_BEGIN__,	/* 不对应具体词典，表征开始 */
	__LEX_TTS_USER_DICT__,		/* TTS发音标注词典 */
	__LEX_ISE_EN_USER_DICT__,	/* 英文评测：用户标注发音词典 */
	__LEX_ISE_CN_USER_DICT__,	/* 中文评测：用户标注拼音词典 */

	__LEX_PINYIN_DICT__,		//汉语带调拼音表及对应TTS发音，如 chuì	哈[=chui4]
	__LEX_PINYIN_SOFT_DICT__,	//汉语轻声拼音表及对应TTS发音，如 bang	哈[=bang5]
	__LEX_PINYIN_CHAIFEN_DICT__,	//汉语拼音拆分表及对应TTS发音，如 zh-ào-zhào	哈[=zhi1] 哈[=ao4] 哈[=zhao4]
	__LEX_OTHER_DIC_END__,		//不对应具体词典，表征结束

	__LEX_END, //不对应具体词典，只是标记词库结束点
	/* !!!!!!以上部分和资源打包强相关,不可随意更改!!!!!! */

	//以下仅表示词条类型，不含有对应lex词典
	__LEX_OTHER_WORDS__,
	__LEX_UNKNOW_WORDS__,		/* unrecognized words. */
	__LEX_WHITESPACE__,		/* 空格 */
	__LEX_DECIMAL__,		/* 小数，如23.5 */
	__LEX_INTEGER__,		/* 数字  如整数、23.5% 23.5‰、￥100、100,000等 */
	__LEX_CHINESE_NUM__,		/* 中文数字读法，如一千五百 或者 一九四五 */
	__LEX_PINYIN__,			/* 汉语拼音 */
	__LEX_NUMERIC__,		/* 整数 */
	__LEX_EN_SENTENCE__,		/* 英文句子 */
	__LEX_LETTER_OR_DIGIT__,	/* 字母数字串 */
} wordseg_lex_t;

/**
 * @brief 初始化分词模块
 *
* @return GCL_OK : 初始化成功
* @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
* @retval -GCL_ERR_NOT_FOUND(206) : 资源无法找到
 */
int wordseg_gcl_init(void);

/**
 * @brief 逆初始化分词模块
 * 
 * @note 只要返回，就表示操作成功
 */
void wordseg_gcl_deinit(void);

/**
 * @brief 对文本进行分词（目前仅支持中文）
 *
 * @param srcU8Text [in] 待分词文本(要求 UTF-8 文本，以 \0 结束）
 * @param pnResult  [out] 返回分词个数.
 * @param ppResult  [out] 返回分词结果.
 *
 * @note
 *      文本类型(wordseg_lex_t)判断规则：
 *          1）全拼音：类型=拼音；
 *          2）汉字个数或拼音个数大于英文单词个数，类型=中文；
 *          3）其他：类型=英文;
 *          调用方式： 
 *              int nResult=0, 
 *              wordseg_token_t pResult=NULL,
 *              调用 wordseg_gcl_process(szU8Text, &nResult, &pResult) 获取分词结果；
 * 注意事项：ppResult 使用的是内部内存，调用者无需 free。
 * 
 * @return GCL_OK : 分词成功
 * @retval -GCL_ERR_INVALID_ARG(202):  错误参数
 * @retval -GCL_ERR_INVALID_STATE(203): 错误状态
 */
int wordseg_gcl_process(const char *srcU8Text, int *pnResult, wordseg_token_t *ppResult);

#ifdef __cplusplus
}
#endif
