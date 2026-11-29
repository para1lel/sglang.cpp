#include "sglang/http_transport.h"

#define FIELD_OFFSET(type, field, offset) _Static_assert(offsetof(type, field) == (offset), #field)

typedef int (*StatusCallback)(void*);
typedef void (*OwnerCallback)(void*);
typedef void (*ResponseCallback)(void*, int, int);
typedef int (*ValidateCallback)(void*, const SglangHttpRequestV1*);
typedef void (*DispatchCallback)(void*, const SglangHttpRequestV1*);
typedef void (*FramingCallback)(void*, const SglangHttpRequestV1*, const char*, const char*);

_Static_assert(sizeof(SglangHttpReceiptV1) == 32, "SglangHttpReceiptV1");
FIELD_OFFSET(SglangHttpReceiptV1, context, 0);
FIELD_OFFSET(SglangHttpReceiptV1, retain, 8);
FIELD_OFFSET(SglangHttpReceiptV1, release, 16);
FIELD_OFFSET(SglangHttpReceiptV1, record_response, 24);
_Static_assert(_Generic(((SglangHttpReceiptV1*)0)->retain,
                   OwnerCallback: (_Bool)1,
                   default: (_Bool)0),
               "retain");
_Static_assert(_Generic(((SglangHttpReceiptV1*)0)->release,
                   OwnerCallback: (_Bool)1,
                   default: (_Bool)0),
               "release");
_Static_assert(_Generic(((SglangHttpReceiptV1*)0)->record_response,
                   ResponseCallback: (_Bool)1,
                   default: (_Bool)0),
               "record_response");

_Static_assert(sizeof(SglangHttpRequestV1) == 152, "SglangHttpRequestV1");
FIELD_OFFSET(SglangHttpRequestV1, method, 0);
FIELD_OFFSET(SglangHttpRequestV1, path, 16);
FIELD_OFFSET(SglangHttpRequestV1, body, 32);
FIELD_OFFSET(SglangHttpRequestV1, host, 48);
FIELD_OFFSET(SglangHttpRequestV1, query, 64);
FIELD_OFFSET(SglangHttpRequestV1, content_type, 80);
FIELD_OFFSET(SglangHttpRequestV1, content_length, 96);
FIELD_OFFSET(SglangHttpRequestV1, content_type_present, 104);
FIELD_OFFSET(SglangHttpRequestV1, content_length_present, 108);
FIELD_OFFSET(SglangHttpRequestV1, socket_fd, 112);
FIELD_OFFSET(SglangHttpRequestV1, receipt, 120);

_Static_assert(sizeof(SglangHttpV1) == 64, "SglangHttpV1");
FIELD_OFFSET(SglangHttpV1, struct_size, 0);
FIELD_OFFSET(SglangHttpV1, validate_headers, 8);
FIELD_OFFSET(SglangHttpV1, dispatch, 16);
FIELD_OFFSET(SglangHttpV1, ready, 24);
FIELD_OFFSET(SglangHttpV1, reader_capacity, 32);
FIELD_OFFSET(SglangHttpV1, shutdown, 40);
FIELD_OFFSET(SglangHttpV1, usage, 48);
FIELD_OFFSET(SglangHttpV1, write_framing_error, 56);
_Static_assert(_Generic(((SglangHttpV1*)0)->validate_headers,
                   ValidateCallback: (_Bool)1,
                   default: (_Bool)0),
               "validate_headers");
_Static_assert(_Generic(((SglangHttpV1*)0)->dispatch,
                   DispatchCallback: (_Bool)1,
                   default: (_Bool)0),
               "dispatch");
_Static_assert(_Generic(((SglangHttpV1*)0)->ready, StatusCallback: (_Bool)1, default: (_Bool)0),
               "ready");
_Static_assert(_Generic(((SglangHttpV1*)0)->reader_capacity,
                   StatusCallback: (_Bool)1,
                   default: (_Bool)0),
               "reader_capacity");
_Static_assert(_Generic(((SglangHttpV1*)0)->shutdown, OwnerCallback: (_Bool)1, default: (_Bool)0),
               "shutdown");
_Static_assert(_Generic(((SglangHttpV1*)0)->usage, OwnerCallback: (_Bool)1, default: (_Bool)0),
               "usage");
_Static_assert(_Generic(((SglangHttpV1*)0)->write_framing_error,
                   FramingCallback: (_Bool)1,
                   default: (_Bool)0),
               "write_framing_error");

int main(void) {
    return 0;
}
