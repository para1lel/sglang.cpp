#pragma once

#include "sglang/service_control.h"

struct ServiceFixtureV1 {
    void (*begin_stream)(void* context, SglangServiceReceiptV1 receipt);
    void (*end_stream)(void* context);
    void (*leave_producer)(void* context);
    unsigned (*closes)(void* context);
    unsigned (*quiesces)(void* context);
    void (*fail_device_once)(void* context);
};

#define SGLANG_SERVICE_FIXTURE_CAPABILITY "sglang.test.service-consumer"
