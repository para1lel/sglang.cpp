#include "composition_fixture.h"

#include <stdlib.h>
#include <string.h>

#ifndef PACKAGE_VERSION
    #define PACKAGE_VERSION "1.0.0"
#endif
#ifndef VALUE
    #define VALUE 10
#endif

struct State {
    struct CompositionFixture fixture;
    int value;
};

static int read_value(void* context) {
    const struct State* state = context;
    return state->value;
}

static int cleanup(void* context, SglangErrorV1* error) {
    struct State* state = context;
    if (composition_consume(&state->fixture, "reject-cleanup")) {
        composition_event(&state->fixture, "cleanup-reject value " PACKAGE_VERSION);
        return composition_error(error, "fixture cleanup rejection");
    }
    composition_event(&state->fixture, "cleanup value " PACKAGE_VERSION);
    free(state);
    return 0;
}

static int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
                 SglangErrorV1* error) {
    struct State* state = calloc(1, sizeof(*state));
    if (state == NULL)
        return composition_error(error, "Could not allocate value state");
    if (composition_configure(&state->fixture, args, error) != 0 ||
        host->track_cleanup(host->context, cleanup, state, error) != 0) {
        free(state);
        return 1;
    }
    *instance = state;
    state->value = VALUE;
    composition_event(&state->fixture, "start value " PACKAGE_VERSION);
    if (composition_consume(&state->fixture, "reject-start"))
        return composition_error(error, "fixture start rejection");
    return 0;
}

static int stop(void* instance, SglangErrorV1* error) {
    struct State* state = instance;
    if (composition_consume(&state->fixture, "reject-stop")) {
        composition_event(&state->fixture, "stop-reject value " PACKAGE_VERSION);
        return composition_error(error, "fixture stop rejection");
    }
    composition_event(&state->fixture, "stop value " PACKAGE_VERSION);
    state->value = -2;
    return 0;
}

static int capability(void* instance, const char* name, SglangCapabilityV1* result,
                      SglangErrorV1* error) {
    static const struct CompositionValueV1 api = {read_value};
    if (strcmp(name, COMPOSITION_VALUE_CAPABILITY) != 0)
        return composition_error(error, "Unknown value capability");
    *result = (SglangCapabilityV1){&api, instance};
    return 0;
}

const SglangPluginV1* sglang_plugin_v1(void) {
    static const SglangCapabilitySpecV1 capabilities[] = {{COMPOSITION_VALUE_CAPABILITY, "1.0.0"}};
    static const SglangPluginV1 descriptor = {
        SGLANG_PLUGIN_ABI_V1,
        sizeof(SglangPluginV1),
        "value",
        PACKAGE_VERSION,
        capabilities,
        1,
        NULL,
        0,
        start,
        stop,
        capability,
    };
    return &descriptor;
}
