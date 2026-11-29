#include "sglang/core/testing/composition_fixture.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <threads.h>
#include <time.h>

#ifndef PACKAGE_VERSION
    #define PACKAGE_VERSION "1.0.0"
#endif
#ifndef REQUIRE_VALUE
    #define REQUIRE_VALUE 0
#endif

struct State {
    struct CompositionFixture fixture;
    const SglangHostV1* host;
    SglangCapabilityV1 value;
    SglangCapabilityV1 dependency;
    pthread_t worker;
    atomic_int closing;
    int worker_started;
};

static void* report_fatal(void* context) {
    struct State* state = context;
    const struct timespec delay = {0, 1000000};
    while (!atomic_load(&state->closing)) {
        if (composition_consume(&state->fixture, "fatal")) {
            state->host->report_fatal(state->host->context, "fixture asynchronous fatal");
            state->host->report_fatal(state->host->context, "fixture second fatal");
            composition_event(&state->fixture, "worker-return coordinator " PACKAGE_VERSION);
            return NULL;
        }
        if (thrd_sleep(&delay, NULL) < -1)
            abort();
    }
    return NULL;
}

static int read_value(const struct State* state) {
    const struct CompositionValueV1* api = state->value.api;
    return api == NULL ? -1 : api->read(state->value.context);
}

static int before_change(void* context, int shutting_down, SglangErrorV1* error) {
    struct State* state = context;
    if (composition_consume(&state->fixture, "reject-before")) {
        composition_event(&state->fixture, "before-reject coordinator " PACKAGE_VERSION " %d",
                          read_value(state));
        return composition_error(error, "fixture before rejection");
    }
    composition_event(&state->fixture, "before coordinator " PACKAGE_VERSION " %d %d",
                      shutting_down, read_value(state));
    state->value = (SglangCapabilityV1){0};
    return 0;
}

static int resolve_value(struct State* state, const SglangCompositionV1* composition,
                         SglangErrorV1* error) {
    SglangCapabilityV1 invalid = {0};
    if (composition->resolve(composition->context, COMPOSITION_VALUE_CAPABILITY, "bad range",
                             &invalid, error) != SGLANG_RESOLVE_ERROR ||
        composition->resolve(composition->context, "absent", "*", &invalid, error) !=
            SGLANG_RESOLVE_NOT_FOUND) {
        return composition_error(error, "Unexpected invalid resolution status");
    }
    const int status = composition->resolve(composition->context, COMPOSITION_VALUE_CAPABILITY,
                                            "^1.0.0", &state->value, error);
    if (status == SGLANG_RESOLVE_ERROR)
        return 1;
    if (status !=
        (composition->package_count == 1 ? SGLANG_RESOLVE_NOT_FOUND : SGLANG_RESOLVE_FOUND))
        return composition_error(error, "Unexpected value resolution status");
    return 0;
}

static int after_change(void* context, const SglangCompositionV1* composition,
                        SglangErrorV1* error) {
    struct State* state = context;
    if (composition->package_count == 0 || composition->package_count > 2 ||
        strcmp(composition->packages[0].name, "coordinator") != 0 ||
        strcmp(composition->packages[0].version, PACKAGE_VERSION) != 0 ||
        (composition->package_count == 2 && strcmp(composition->packages[1].name, "value") != 0)) {
        return composition_error(error, "Unexpected composition metadata");
    }
    if (resolve_value(state, composition, error) != 0)
        return 1;
    if (composition_consume(&state->fixture, "reject-after")) {
        composition_event(&state->fixture, "after-reject coordinator " PACKAGE_VERSION " %d",
                          read_value(state));
        return composition_error(error, "fixture after rejection");
    }
    composition_event(&state->fixture, "after coordinator " PACKAGE_VERSION " %d %" PRIu64,
                      read_value(state), composition->generation);
    return 0;
}

static int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
                 SglangErrorV1* error) {
    struct State* state = calloc(1, sizeof(*state));
    if (state == NULL)
        return composition_error(error, "Could not allocate coordinator state");
    *instance = state;
    if (composition_configure(&state->fixture, args, error) != 0) {
        *instance = NULL;
        free(state);
        return 1;
    }
    state->host = host;
    atomic_init(&state->closing, 0);
    if (REQUIRE_VALUE) {
        if (host->resolve(host->context, COMPOSITION_VALUE_CAPABILITY, &state->dependency, error) !=
            0) {
            return 1;
        }
        const struct CompositionValueV1* api = state->dependency.api;
        composition_event(&state->fixture, "bind coordinator %d",
                          api->read(state->dependency.context));
    }
    composition_event(&state->fixture, "start coordinator " PACKAGE_VERSION);
    if (state->fixture.watch_fatal) {
        if (host->struct_size < sizeof(*host) || host->report_fatal == NULL ||
            pthread_create(&state->worker, NULL, report_fatal, state) != 0) {
            return composition_error(error, "Could not start fatal reporter");
        }
        state->worker_started = 1;
    }
    return 0;
}

static int stop(void* instance, SglangErrorV1* error) {
    struct State* state = instance;
    if (state->value.api != NULL)
        return composition_error(error, "Value still bound during coordinator stop");
    if (state->dependency.api != NULL) {
        const struct CompositionValueV1* api = state->dependency.api;
        composition_event(&state->fixture, "unbind coordinator %d",
                          api->read(state->dependency.context));
    }
    if (state->worker_started) {
        atomic_store(&state->closing, 1);
        if (pthread_join(state->worker, NULL) != 0)
            return composition_error(error, "Could not join fatal reporter");
    }
    composition_event(&state->fixture, "stop coordinator " PACKAGE_VERSION);
    free(state);
    return 0;
}

static int capability(void* instance, const char* name, SglangCapabilityV1* result,
                      SglangErrorV1* error) {
    static const SglangLifecycleV1 api = {sizeof(SglangLifecycleV1), before_change, after_change};
    if (strcmp(name, SGLANG_LIFECYCLE_CAPABILITY) != 0)
        return composition_error(error, "Unknown coordinator capability");
    *result = (SglangCapabilityV1){&api, instance};
    return 0;
}

const SglangPluginV1* sglang_plugin_v1(void) {
    static const SglangCapabilitySpecV1 capabilities[] = {
        {SGLANG_LIFECYCLE_CAPABILITY, SGLANG_LIFECYCLE_VERSION},
    };
    static const SglangDependencyV1 dependencies[] = {{COMPOSITION_VALUE_CAPABILITY, "^1.0.0"}};
    static const SglangPluginV1 descriptor = {
        SGLANG_PLUGIN_ABI_V1,
        sizeof(SglangPluginV1),
        "coordinator",
        PACKAGE_VERSION,
        capabilities,
        1,
        REQUIRE_VALUE ? dependencies : NULL,
        REQUIRE_VALUE,
        start,
        stop,
        capability,
        NULL,
        NULL,
    };
    return &descriptor;
}
