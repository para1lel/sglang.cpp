#pragma once

#include <sys/types.h>

#ifdef __cplusplus
extern "C" int sglang_lmcache_pidfd_open(pid_t pid);
#else
int sglang_lmcache_pidfd_open(pid_t pid);

#endif
