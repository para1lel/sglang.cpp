#include "sglang/sequence_cache/detail/lmcache_pidfd.h"

#include <sys/syscall.h>

extern long syscall(long number, ...);

#ifndef SYS_pidfd_open
    #ifndef __x86_64__
        #error "Linux pidfd_open syscall definition is required"
    #endif
    #define SGLANG_PIDFD_OPEN_SYSCALL 434
#else
    #define SGLANG_PIDFD_OPEN_SYSCALL SYS_pidfd_open
#endif

int sglang_lmcache_pidfd_open(pid_t pid) {
    return (int)syscall(SGLANG_PIDFD_OPEN_SYSCALL, pid, 0);
}
