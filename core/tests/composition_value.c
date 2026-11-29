#include "sglang/core/testing/composition_fixture.h"

#include <stdlib.h>
#include <string.h>

#ifndef PACKAGE_VERSION
    #define PACKAGE_VERSION "1.0.0"
#endif
#ifndef VALUE
    #define VALUE 10
#endif
#ifndef PRIVATE_ARGUMENTS
    #define PRIVATE_ARGUMENTS 0
#endif

struct State {
    struct CompositionFixture fixture;
    int value;
};

static int configure_value(struct State* state, const SglangPluginArgsV1* args,
                           SglangErrorV1* error) {
    state->value = VALUE;
    if (!PRIVATE_ARGUMENTS)
        return composition_configure(&state->fixture, args, error);
    if (args->argc < 1 || args->argc > 2 || args->argv[0][0] == '\0' ||
        args->argv[args->argc] != NULL) {
        return composition_error(error, "Invalid private value arguments");
    }
    if (args->argc == 2) {
        if (strcmp(args->argv[1], "--value=20") != 0)
            return composition_error(error, "Unrecognized private value option");
        state->value = 20;
    }
    return composition_paths(&state->fixture, error);
}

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
    if (configure_value(state, args, error) != 0 ||
        host->track_cleanup(host->context, cleanup, state, error) != 0) {
        free(state);
        return 1;
    }
    *instance = state;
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

#ifndef COMPOSITION_LEGACY_DESCRIPTOR
static int validate_args(const SglangPluginArgsV1* args, SglangErrorV1* error) {
    struct State state = {0};
    return configure_value(&state, args, error);
}
#endif

#ifdef COMPOSITION_LEGACY_DESCRIPTOR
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
#else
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
        validate_args,
        "  --fixture  Run the value package fixture",
    };
    return &descriptor;
}
#endif
