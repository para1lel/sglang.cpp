#include "sglang/model_api.h"
#include "sglang/model_batch_api.h"

#include <stdlib.h>
#include <string.h>

static const void* instance_identity(const void* context) {
    return context;
}

#ifdef SGLANG_TEST_BATCH_PROVIDER
    #define SGLANG_TEST_PROVIDER_NAME "scheduler-test-model-batch"
static const SglangModelBatchV1 table = {
    .struct_size = sizeof(SglangModelBatchV1),
    .instance_identity = instance_identity,
};
static const SglangCapabilitySpecV1 capability = {
    .name = SGLANG_MODEL_BATCH_CAPABILITY,
    .version = SGLANG_MODEL_BATCH_VERSION,
};
#else
    #define SGLANG_TEST_PROVIDER_NAME "scheduler-test-model"
static const SglangModelV1 table = {
    .struct_size = sizeof(SglangModelV1),
    .instance_identity = instance_identity,
};
static const SglangCapabilitySpecV1 capability = {
    .name = SGLANG_MODEL_CAPABILITY,
    .version = SGLANG_MODEL_VERSION,
};
#endif

static int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
                 SglangErrorV1* error) {
    (void)host;
    (void)args;
    (void)error;
    *instance = malloc(1);
    return *instance == NULL ? 1 : 0;
}

static int stop(void* instance, SglangErrorV1* error) {
    free(instance);
    (void)error;
    return 0;
}

static int get_capability(void* instance, const char* name, SglangCapabilityV1* result,
                          SglangErrorV1* error) {
    (void)error;
    if (strcmp(name, capability.name) != 0)
        return SGLANG_RESOLVE_NOT_FOUND;
    *result = (SglangCapabilityV1){&table, instance};
    return SGLANG_RESOLVE_FOUND;
}

static const SglangPluginV1 plugin = {
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    SGLANG_TEST_PROVIDER_NAME,
    "1.0.0",
    &capability,
    1,
    NULL,
    0,
    start,
    stop,
    get_capability,
    NULL,
    NULL,
};

const SglangPluginV1* sglang_plugin_v1(void) {
    return &plugin;
}
