#pragma once

#define fixture_capability "fixture.identity"

struct FixtureIdentity {
    const char* (*get)(void* context);
};
#ifndef __cplusplus
typedef struct FixtureIdentity FixtureIdentity;
#endif

#ifdef __cplusplus
    #include <filesystem>
    #include <string_view>

extern "C" {
void fixture_event_c(const char* subject, const char* event);
int fixture_consume_flag(const char* name);
}

std::filesystem::path fixture_dir();
void fixture_event(std::string_view subject, const char* event);
bool wait_for_fixture(std::string_view name);
#else
void fixture_event_c(const char* subject, const char* event);
int fixture_consume_flag(const char* name);
#endif
