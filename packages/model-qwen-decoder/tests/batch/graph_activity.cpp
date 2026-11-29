#include <cupti.h>
#include <cupti_activity.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <print>
#include <system_error>

namespace {

struct Activity {
    FILE* trace = nullptr;
    bool record_kernels = false;
};

Activity& activity() {
    static Activity state;
    return state;
}

void check(CUptiResult result) {
    if (result != CUPTI_SUCCESS) {
        const char* message = nullptr;
        (void)cuptiGetResultString(result, &message);
        (void)std::fputs("CUPTI activity error: ", stderr);
        (void)std::fputs(message == nullptr ? "(null)\n" : message, stderr);
        if (message != nullptr) {
            (void)std::fputc('\n', stderr);
        }
        std::abort();
    }
}

template <class RecordLimit>
void request_buffer(std::uint8_t** buffer, std::size_t* size, RecordLimit* max_records) {
    *size = std::size_t{2} * 1024 * 1024;
    *buffer = static_cast<std::uint8_t*>(std::malloc(*size));
    if (*buffer == nullptr) {
        std::abort();
    }
    *max_records = 0;
}

void record_kernel(const CUpti_ActivityKernel13& kernel) {
    std::println(activity().trace, "node\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", +kernel.graphId,
                 +kernel.graphNodeId, +kernel.correlationId, +kernel.deviceId, +kernel.start,
                 +kernel.end, kernel.name != nullptr ? kernel.name : "(null)", +kernel.gridX,
                 +kernel.gridY, +kernel.gridZ);
}

void record_api(const CUpti_ActivityAPI& api, bool runtime) {
    const char* name = nullptr;
    check(cuptiGetCallbackName(runtime ? CUPTI_CB_DOMAIN_RUNTIME_API : CUPTI_CB_DOMAIN_DRIVER_API,
                               api.cbid, &name));
    if (name == nullptr ||
        (std::strstr(name, "Graph") == nullptr && std::strstr(name, "Capture") == nullptr &&
         (!activity().record_kernels || std::strstr(name, "LaunchKernel") == nullptr)))
        return;
    std::println(activity().trace, "{}\t{}\t{}\t{}\t{}\t{}", runtime ? "runtime" : "driver", name,
                 +api.correlationId, +api.returnValue, +api.start, +api.end);
}

void record_graph(const CUpti_ActivityGraphTrace2& graph) {
    std::println(activity().trace, "gpu\t{}\t{}\t{}\t{}\t{}\t{}\t{}", +graph.correlationId,
                 +graph.graphId, +graph.deviceId, +graph.contextId, +graph.streamId, +graph.start,
                 +graph.end);
}

void complete_buffer(CUcontext context, std::uint32_t stream, std::uint8_t* buffer,
                     std::size_t buffer_size, std::size_t valid_size) try {
    if (valid_size > buffer_size)
        std::abort();
    auto* trace = activity().trace;
    flockfile(trace);
    if (valid_size != 0) {
        CUpti_Activity* record = nullptr;
        while (true) {
            const auto status = cuptiActivityGetNextRecord(buffer, valid_size, &record);
            if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) {
                break;
            }
            check(status);
            if (record->kind == CUPTI_ACTIVITY_KIND_GRAPH_TRACE) {
                const auto& graph = *reinterpret_cast<CUpti_ActivityGraphTrace2*>(record);
                record_graph(graph);
                continue;
            }
            if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
                const auto& kernel = *reinterpret_cast<CUpti_ActivityKernel13*>(record);
                record_kernel(kernel);
                continue;
            }
            if (record->kind != CUPTI_ACTIVITY_KIND_RUNTIME &&
                record->kind != CUPTI_ACTIVITY_KIND_DRIVER) {
                continue;
            }
            record_api(*reinterpret_cast<CUpti_ActivityAPI*>(record),
                       record->kind == CUPTI_ACTIVITY_KIND_RUNTIME);
        }
    }
    std::size_t dropped = 0;
    check(cuptiActivityGetNumDroppedRecords(context, stream, &dropped));
    if (dropped != 0U) {
        std::println(trace, "dropped\t{}", dropped);
    }
    funlockfile(trace);
    std::free(buffer);
} catch (const std::system_error&) {
    std::abort();
}

void flush() {
    check(cuptiActivityFlushAll(0));
    (void)std::fflush(activity().trace);
}

__attribute__((constructor)) void enable() {
    const char* path = std::getenv("BATCH_GRAPH_ACTIVITY");
    if (path == nullptr) {
        return;
    }
    auto& state = activity();
    state.record_kernels = std::getenv("BATCH_KERNEL_ACTIVITY") != nullptr;
    const bool record_nodes = std::getenv("BATCH_GRAPH_NODE_ACTIVITY") != nullptr;
    state.trace = std::fopen(path, "w");
    if (state.trace == nullptr) {
        std::perror(path);
        std::abort();
    }
    check(cuptiActivityRegisterCallbacks(request_buffer, complete_buffer));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_DRIVER));
    check(cuptiActivityEnable(record_nodes ? CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL
                                           : CUPTI_ACTIVITY_KIND_GRAPH_TRACE));
    if (std::atexit(flush) != 0) {
        std::abort();
    }
}

}

extern "C" std::uint64_t batch_graph_activity_timestamp() {
    std::uint64_t timestamp = 0;
    check(cuptiGetTimestamp(&timestamp));
    return timestamp;
}

extern "C" std::uint32_t batch_graph_activity_device() {
    std::uint32_t device = 0;
    check(cuptiGetDeviceId(nullptr, &device));
    return device;
}
