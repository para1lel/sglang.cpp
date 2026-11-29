#include "sglang/core/plugin_api.h"

extern "C" const SglangPluginV1* sglang_reader_queue_plugin();

const SglangPluginV1* sglang_plugin_v1() {
    return sglang_reader_queue_plugin();
}
