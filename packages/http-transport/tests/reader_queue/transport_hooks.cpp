#include <cerrno>
#include <cstring>
#include <netinet/in.h>
#include <sys/socket.h>

extern "C" void reader_queue_listening(int descriptor);
extern "C" void* reader_queue_before_accept(int* failure);
extern "C" void reader_queue_after_accept(int descriptor, void* burst);

extern "C" int real_bind(int descriptor, const sockaddr* address,
                         socklen_t length) asm("__real_bind");
extern "C" int wrapped_bind(int descriptor, const sockaddr* address,
                            socklen_t length) asm("__wrap_bind");

int wrapped_bind(int descriptor, const sockaddr* address, socklen_t length) {
    sockaddr_in loopback{};
    if (length != sizeof(loopback) || address->sa_family != AF_INET) {
        return real_bind(descriptor, address, length);
    }
    std::memcpy(&loopback, address, sizeof(loopback));
    loopback.sin_port = 0;
    return real_bind(descriptor, reinterpret_cast<const sockaddr*>(&loopback), length);
}

extern "C" int real_listen(int listener, int backlog) asm("__real_listen");
extern "C" int wrapped_listen(int listener, int backlog) asm("__wrap_listen");

int wrapped_listen(int listener, int backlog) {
    const int status = real_listen(listener, backlog);
    if (status == 0) {
        reader_queue_listening(listener);
    }
    return status;
}

extern "C" int real_accept(int listener, sockaddr* address, socklen_t* length,
                           int flags) asm("__real_accept4");
extern "C" int wrapped_accept(int listener, sockaddr* address, socklen_t* length,
                              int flags) asm("__wrap_accept4");

int wrapped_accept(int listener, sockaddr* address, socklen_t* length, int flags) {
    int failure = 0;
    auto* const burst = reader_queue_before_accept(&failure);
    if (failure != 0) {
        errno = failure;
        return -1;
    }
    const int descriptor = real_accept(listener, address, length, flags);
    if (descriptor >= 0 && burst != nullptr) {
        reader_queue_after_accept(descriptor, burst);
    }
    return descriptor;
}
