#ifndef SGLANG_HTTP_TRANSPORT_H
#define SGLANG_HTTP_TRANSPORT_H

#include "sglang/core/plugin_api.h"

#define SGLANG_HTTP_CAPABILITY "sglang.http"
#define SGLANG_HTTP_VERSION "1.0.0"

#ifndef __cplusplus
typedef struct SglangHttpReceiptV1 SglangHttpReceiptV1;
typedef struct SglangHttpRequestV1 SglangHttpRequestV1;
typedef struct SglangHttpV1 SglangHttpV1;
#endif

struct SglangHttpReceiptV1 {
    void* context;
    void (*retain)(void* context);
    void (*release)(void* context);
    void (*record_response)(void* context, int status, int failed);
};

struct SglangHttpRequestV1 {
    SglangStringV1 method;
    SglangStringV1 path;
    SglangStringV1 body;
    SglangStringV1 host;
    SglangStringV1 query;
    SglangStringV1 content_type;
    size_t content_length;
    int content_type_present;
    int content_length_present;
    int socket_fd;
    SglangHttpReceiptV1 receipt;
};

struct SglangHttpV1 {
    uint32_t struct_size;
    int (*validate_headers)(void* context, const SglangHttpRequestV1* request);
    void (*dispatch)(void* context, const SglangHttpRequestV1* request);
    int (*ready)(void* context);
    int (*reader_capacity)(void* context);
    void (*shutdown)(void* context);
    void (*usage)(void* context);
    void (*write_framing_error)(void* context, const SglangHttpRequestV1* request,
                                const char* status, const char* message);
};

#endif
