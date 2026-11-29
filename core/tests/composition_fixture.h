#ifndef SGLANG_TEST_COMPOSITION_FIXTURE_H
#define SGLANG_TEST_COMPOSITION_FIXTURE_H

#include "sglang/core/plugin_api.h"

#define COMPOSITION_VALUE_CAPABILITY "fixture.value"

struct CompositionValueV1 {
    int (*read)(void* context);
};

struct CompositionFixture {
    const char* events;
    const char* controls;
    int watch_fatal;
};

int composition_configure(struct CompositionFixture* fixture, const SglangPluginArgsV1* args,
                          SglangErrorV1* error);
int composition_error(SglangErrorV1* error, const char* message);
void composition_event(const struct CompositionFixture* fixture, const char* format, ...);
int composition_consume(const struct CompositionFixture* fixture, const char* control);

#endif
