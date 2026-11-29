#ifndef SGLANG_TEST_COMPOSITION_FIXTURE_H
#define SGLANG_TEST_COMPOSITION_FIXTURE_H

#ifdef COMPOSITION_LEGACY_DESCRIPTOR
    #define SglangPluginV1 SglangPluginCurrentV1
    #define sglang_plugin_v1 composition_current_plugin_entry
#endif
#include "sglang/core/plugin_api.h"
#ifdef COMPOSITION_LEGACY_DESCRIPTOR
    #undef SglangPluginV1
    #undef sglang_plugin_v1

typedef struct SglangPluginV1 SglangPluginV1;

struct SglangPluginV1 {
    uint32_t abi_version;
    uint32_t struct_size;
    const char* name;
    const char* version;
    const SglangCapabilitySpecV1* capabilities;
    size_t capability_count;
    const SglangDependencyV1* dependencies;
    size_t dependency_count;
    int (*start)(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
                 SglangErrorV1* error);
    int (*stop)(void* instance, SglangErrorV1* error);
    int (*get_capability)(void* instance, const char* name, SglangCapabilityV1* capability,
                          SglangErrorV1* error);
};

_Static_assert(sizeof(SglangPluginV1) == offsetof(SglangPluginCurrentV1, validate_args),
               "The legacy descriptor must be the exact previous size");

    #pragma GCC visibility push(default)
const SglangPluginV1* sglang_plugin_v1(void);
    #pragma GCC visibility pop
#endif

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
int composition_paths(struct CompositionFixture* fixture, SglangErrorV1* error);
void composition_event(const struct CompositionFixture* fixture, const char* format, ...);
int composition_consume(const struct CompositionFixture* fixture, const char* control);

#endif
