#include "sglang/http_transport/testing/plugin_fixture.h"
#include "sglang/core/plugin_api.h"

#include <stdlib.h>
#include <string.h>

#ifndef FIXTURE_VERSION
    #define FIXTURE_VERSION "1.0.0"
#endif
#ifndef FIXTURE_FAIL_START
    #define FIXTURE_FAIL_START 0
#endif
#ifndef FIXTURE_FAIL_CLEANUP
    #define FIXTURE_FAIL_CLEANUP 0
#endif

static const char version[] = FIXTURE_VERSION;
static const SglangCapabilitySpecV1 capabilities[] = {{fixture_capability, "1.1.0"}};

static const char* identify(void* context) {
    return context;
}

static const FixtureIdentity identity = {identify};

static void write_error(SglangErrorV1* error, const char* message) {
    size_t length = 0;
    while (length + 1 < sizeof(error->message) && message[length] != '\0') {
        error->message[length] = message[length];
        ++length;
    }
    error->message[length] = '\0';
}

static int dispose_outer(void* context, SglangErrorV1* error) {
    (void)error;
    fixture_event_c(context, "cleanup-outer");
    free(context);
    return 0;
}

static int dispose_inner(void* context, SglangErrorV1* error) {
    if (FIXTURE_FAIL_CLEANUP && fixture_consume_flag("fail-cleanup")) {
        fixture_event_c(context, "cleanup-failed");
        write_error(error, "fixture cleanup deferred");
        return -1;
    }
    fixture_event_c(context, "cleanup-inner");
    return 0;
}

static int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
                 SglangErrorV1* error) {
    (void)args;
    char* value = malloc(sizeof(version));
    if (value == NULL) {
        write_error(error, "could not allocate fixture version");
        return -1;
    }
    for (size_t index = 0; index < sizeof(version); ++index) {
        value[index] = version[index];
    }
    if (host->track_cleanup(host->context, dispose_outer, value, error) != 0) {
        free(value);
        return -1;
    }
    if (host->track_cleanup(host->context, dispose_inner, value, error) != 0) {
        return -1;
    }
    fixture_event_c(value, "start");
    if (FIXTURE_FAIL_START) {
        write_error(error, "fixture activation failed");
        return -1;
    }
    *instance = value;
    return 0;
}

static int stop(void* instance, SglangErrorV1* error) {
    if (fixture_consume_flag("fail-stop")) {
        fixture_event_c(instance, "stop-failed");
        write_error(error, "fixture stop deferred");
        return -1;
    }
    fixture_event_c(instance, "stop");
    return 0;
}

static int get_capability(void* instance, const char* name, SglangCapabilityV1* capability,
                          SglangErrorV1* error) {
    (void)error;
    if (strcmp(name, fixture_capability) != 0) {
        return -1;
    }
    *capability = (SglangCapabilityV1){&identity, instance};
    return 0;
}

static const SglangPluginV1 plugin = {
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "fixture-provider",
    version,
    capabilities,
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
