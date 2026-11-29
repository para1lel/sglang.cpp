#ifndef SGLANG_QWEN_CHECKPOINT_FILE_H
#define SGLANG_QWEN_CHECKPOINT_FILE_H

#ifdef __cplusplus
extern "C" {
int sglang_qwen_open_checkpoint_file(const char* path, int flags);
}
#else
int sglang_qwen_open_checkpoint_file(const char* path, int flags);
#endif

#endif
