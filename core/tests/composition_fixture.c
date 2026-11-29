#include "sglang/core/testing/composition_fixture.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int composition_paths(struct CompositionFixture* fixture, SglangErrorV1* error) {
    fixture->events = getenv("SGLANG_FIXTURE_EVENTS");
    fixture->controls = getenv("SGLANG_FIXTURE_CONTROLS");
    if (fixture->events == NULL || fixture->controls == NULL)
        return composition_error(error, "Missing fixture paths");
    return 0;
}

int composition_configure(struct CompositionFixture* fixture, const SglangPluginArgsV1* args,
                          SglangErrorV1* error) {
    if (args->argc != 5 || args->argv[0][0] == '\0' || args->argv[args->argc] != NULL ||
        strcmp(args->argv[3], "--help") != 0) {
        return composition_error(error, "Unexpected forwarded arguments");
    }
    if (composition_paths(fixture, error) != 0)
        return 1;
    if (strcmp(args->argv[1], fixture->events) != 0 ||
        strcmp(args->argv[2], fixture->controls) != 0) {
        return composition_error(error, "Unexpected fixture paths");
    }
    fixture->watch_fatal = strcmp(args->argv[4], "--watch-fatal") == 0;
    if (!fixture->watch_fatal && strcmp(args->argv[4], "--fixture") != 0)
        return composition_error(error, "Unexpected fixture mode");
    return 0;
}

int composition_error(SglangErrorV1* error, const char* message) {
    size_t index = 0;
    for (; index + 1 < sizeof(error->message) && message[index] != '\0'; ++index)
        error->message[index] = message[index];
    error->message[index] = '\0';
    return 1;
}

void composition_event(const struct CompositionFixture* fixture, const char* format, ...) {
    FILE* file = fopen(fixture->events, "a");
    if (file == NULL)
        abort();
    va_list args;
    va_start(args, format);
    const int written = vfprintf(file, format, args);
    va_end(args);
    if (written < 0 || fputc('\n', file) == EOF || fclose(file) != 0)
        abort();
}

int composition_consume(const struct CompositionFixture* fixture, const char* control) {
    char path[4096];
    const size_t directory_size = strlen(fixture->controls);
    const size_t filename_size = strlen(control);
    if (directory_size + filename_size + 2 > sizeof(path))
        abort();
    for (size_t index = 0; index < directory_size; ++index)
        path[index] = fixture->controls[index];
    path[directory_size] = '/';
    for (size_t index = 0; index <= filename_size; ++index)
        path[directory_size + 1 + index] = control[index];
    const int removed = remove(path);
    if (removed != 0 && errno != ENOENT)
        abort();
    return removed == 0;
}
