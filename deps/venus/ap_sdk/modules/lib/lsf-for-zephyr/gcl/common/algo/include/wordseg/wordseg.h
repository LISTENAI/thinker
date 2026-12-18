/*
* SPDX-License-Identifier: Apache-2.0
*/
#ifndef __WORD_SEG_H__
#define __WORD_SEG_H__

#include "wordseg_err.h"
#include "wordseg_type.h"


#ifdef __cplusplus
extern "C" {
#endif /* C++ */

	/* 获取引擎版本号 */
	WS_API const char * wordseg_getversion(void);

	/*
	* 引擎初始化
	* @param pAuthAddr			[in] 鉴权信息的地址
	* @param pAuthSize			[in] 鉴权信息的大小
	* @param pHashRes			[in] 资源hash部分，该部分需要能放在RAM最好，支持按照文件方式读取，具体读取方式应用层回调实现
									文件读取：data_res需要传句柄，应用层负责文件句柄打开和关闭
									内存读取：data_res需要传内存首地址
	* @param pReadHashResFunc	[in] 回调钩子函数，满足对文件或内存的回调读取  typedef int(*PWSCallBack)(void *p, int offset, int size, void *dst, int dst_size);
	* @param pDataRes			[in] 资源data部分，该部分需要能放在RAM最好，支持按照文件方式读取，具体读取方式应用层回调实现
									文件读取：data_res需要传句柄，应用层负责文件句柄打开和关闭
									内存读取：data_res需要传内存首地址
	* @param pReadDataResFunc	[in] 回调钩子函数，满足对文件或内存的回调读取  typedef int(*PWSCallBack)(void *p, int offset, int size, void *dst, int dst_size);
	* @param pResidentBuf		[in/out] 常驻内存，初始化后直到wordseg_uninit不可与其他模块复用；
	* @param pResidentBufSize	[in/out] 常驻内存大小的指针，当pResidentBuf传入NULL，会通过该指针返回需要的内存字节数；当不为NULL，用于检测pResidentBuf大小是否够用；
	* @param pTmpBuf			[in/out] 临时内存，每次分词的临时内存，可与其他模块复用
	* @param pTmpBufSize		[in/out] 临时内存大小的指针，当pTmpBuf传入NULL，会通过该指针返回需要的内存字节数；当不为NULL，用于检测pTmpBuf大小是否够用；
	* @param pUserInfo			[in] 传入授权解密的字符串
	*/	
	WS_API int wordseg_auth_init(unsigned char * pAuthAddr, int pAuthSize, const char * pHashRes, const PWSCallBack pReadHashResFunc, void * pDataRes, const PWSCallBack pReadDataResFunc, 
		void * pResidentBuf, int * pResidentBufSize, void *pTmpBuf, int * pTmpBufSize, void * pUserInfo);

	/*
	*  完成一次分词
	* @param handle     [in] wordseg_auth_init返回的工作句柄
	* @param szU8Text   [in] 待分词文本(要求UTF-8文本，以\0结束）
	* @param pnResult   [out] 返回分词个数。
	* @param ppResult   [out] 返回分词结果
	* @param pTextAttr  [out] 若输入非NULL，则返回文本类型和修正后文本信息
       文本类型判断规则：1）全拼音：类型=拼音； 2）汉字个数或拼音个数大于英文单词个数，类型=中文； 3）其他：类型=英文;
	* 识字笔调用方式：外部申请int nResult=0, wordseg_token_t pResult=NULL, 调用wordseg_do(handle, szU8Text, &nResult, &pResult)获取分词结果；
	  注意事项：pResult使用的是内部内存，调用者无需free。
	*/
	WS_API int wordseg_do(void * pResidentBuf, const char * szU8Text, int * pnResult, wordseg_token_t * ppResult, p_text_attr pTextAttr);

	/*
	*  针对要送入TTS的文本进行修正（实现原来TTS用户词典标注发音功能）
	* @param handle      [in] wordseg_auth_init返回的工作句柄
	* @param pInputText  [in] 准备送入TTS的文本(要求UTF-8文本，以\0结束）
	* @param pOutputText [in/out] 调用者负责内存申请和释放，建议申请内存大小至少是pInputText大小的5倍以上(例如输入“装“,TTS标注为"装[=zhuang1]")	                     
								  若输出pOutputText内存不足，则不进行修改，直接拷贝pInputText内容	
	*/
	WS_API int wordseg_get_tts_text(void * pResidentBuf, const char *pInputText, char *pOutputText, int nOutputTextSize);
	
	/*
	*  针对要送入评测的文本进行修正（针对一些多发音的字进行干预）
	* @param handle      [in] wordseg_auth_init返回的工作句柄
	* @param pInputText  [in] 准备送入评测的文本(要求UTF-8文本，以\0结束）
	  @param text_type   [in]输入文本的语种，目前仅支持TEXT_TYPE_CN和TEXT_TYPE_EN二个值；
	* @param pOutputText [in/out] 调用者负责内存申请和释放，建议申请内存大小至少是pInputText大小的5倍以上(例如输入“装“,TTS标注为"装<zhuang1>")
						若输出pOutputText内存不足，则不进行修改，直接拷贝pInputText内容
	  返回值说明：TC_WSErrID_CnIsePinyinTagMore 该返回值表示对输入文本进行了修改，但是输出结果里评测标注的拼音数介于总汉字数(1/3,1)之间了，评测不支持，应用层需要使用原文本送入评测
	  测试用例：如输入“且鞮侯 且鞮侯”输出是“且<ju1>鞮侯 且<ju1>鞮侯”
	*/
	WS_API int wordseg_get_ise_text(void * pResidentBuf, const char *pInputText, text_language_type pTextType, char *pOutputText, int nOutputTextSize);

	/*
	*  进行参数设置，在调用wordseg_auth_init后设置
	* @param handle     [in] wordseg_auth_init返回的工作句柄
	* @param param		[in] 目前仅支持 WORDSEG_PARAM_PROCESS_TRANSTXT
	* @param param_value   [int] 参数值。	
	*/
	WS_API int wordseg_setparam(void * pResidentBuf, int nParam, int nParamValue);

	/*
	*  对输入文本进行中文/英文判断
	*  判断规则：没有汉字和带调拼音，就是英文
	* @param handle     [in] wordseg_auth_init返回的工作句柄
	* @param szU8Text   [in] 待分词文本(要求UTF-8文本，以\0结束）
	* @param pTextAttr  [out] 若输入非NULL，则返回文本类型和修正后文本信息  TEXT_TYPE_CN/TEXT_TYPE_EN
	注意事项：wordseg_auth_init之后才能调用。
    备注： 和wordseg_do返回的文本类型区别是没有拼音类型，仅会返回 TEXT_TYPE_CN/TEXT_TYPE_EN
	*/
	WS_API int wordseg_get_texttype(void * pResidentBuf, const char *szU8Text, p_text_attr pTextAttr);

	/*
	*  引擎逆初始化，内存释放等
	* @param handle     [in] wordseg_auth_init返回的工作句柄
	*/
	WS_API int wordseg_uninit(void *pResidentBuf);

	/*
	*  生成词典资源
	* @param lex_dir       [in]词典lex和ini所在目录，如"./resource/lex_taoyun/"，注意事项：目录结尾一定要有"/"or"\\"
	* @param hash_res_file [in] 文件名，生成的分词资源有二个文件，其中之一
	* @param data_res_file [in] 文件名，生成的分词资源有二个文件，其中之一
	*/
#ifdef WIN32
	WS_API int __stdcall wordseg_builddict(const char *szLexDir, const char *szHashResFile, const char *szDataResFile);
#else
	WS_API int wordseg_builddict(const char *lex_dir, const char *hash_res_file, const char *data_res_file);
#endif	
	
	/* 功能：实现国际音标转为讯飞音标 International phonetic alphabet 
	* @param szIPA			[in] 国际音标串(utf8, 以0结尾)	 如  ˈbedruːm
	* @param szIPASplit		[out]对szIPA进行音素拆分（注意：内存由调用者分配，建议长度大于szIPA字符串长度的3-4倍）  如 b e dr uː m 	
	* @param szIflyPhone	[out]szIPA转成的讯飞音标体系，每个phone之间用空格隔开	   （注意：内存由调用者分配，建议长度大于szIPA字符串长度的3-4倍） 如 b eh dr uw m
	*/
	WS_API int IPA2IflyPhone(const char* szIPA, char* szIPASplit, char* szIflyPhone);
	
	/*
	*  生成随机加密串
	* @param pAuthCode      [out] 随机字串的地址
	* @param pSizebyte 		[out] 随机字符的长度
	*/
	WS_API int wordseg_get_authcode(void** 	pAuthCode, int* pSizebyte);

#ifdef __cplusplus
} /* extern "C" */
#endif /* C++ */

#endif /*end ifndef*/

