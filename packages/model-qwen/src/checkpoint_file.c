#include "sglang/model_qwen/detail/checkpoint_file.h"

#include <fcntl.h>

int sglang_qwen_open_checkpoint_file(const char* path, int flags) {
    return open(path, flags);
}
