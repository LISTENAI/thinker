#ifndef __AUTH_H__
#define __AUTH_H__

#define CAPACITY_OCR3       "OCR3;"      // 3MB OCR
#define CAPACITY_OCR4       "OCR4;"      // 4MB OCR
#define CAPACITY_XTTS100    "XTTS100;"   // XTTS1.0
#define CAPACITY_XTTS110    "XTTS110;"   // XTTS1.1
#define CAPACITY_TRANS      "TRANS;"     // 翻译
#define CAPACITY_PLAY       "PLAY;"      // 播音
#define CAPACITY_RECORD     "RECORD;"    // 录音
#define CAPACITY_CSP_W      "CSP_W;"     // 单词评测
#define CAPACITY_CSP_S      "CSP_S;"     // 句子评测
#define CAPACITY_WSP        "WSP;"       // 品读
#define CAPACITY_RSA        "RSA;"       // 软核授权
#define CAPACITY_WORD_SEG   "WORD_SEG;"  // 分词
#define CAPACITY_DICT128    "DICT128;"   // 词典128MB
#define CAPACITY_DICT256    "DICT256;"   // 词典256MB
#define CAPACITY_DICT512    "DICT512;"   // 词典512MB
#define CAPACITY_SPD        "DETECT_SIT;"   // 坐姿检测
#define CAPACITY_ASR        "SDK_ASR;"   // 离线中英文语音识别

#ifdef CONFIG_AUTH
extern int auth_init(void);
bool auth_check(char *raw);
#else
static int auth_init(void)
{
    return 0;
}
static bool auth_check(char *raw)
{
    return true;
}
#endif

#endif // __AUTH_H__