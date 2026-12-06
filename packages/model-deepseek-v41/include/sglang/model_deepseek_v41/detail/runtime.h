#pragma once

#include "sglang/decoder.h"
#include "sglang/decoder_constraint.h"
#include "sglang/model_dep_batch_api.h"
#include "sglang/model_deepseek_v41/checkpoint.h"
#include "sglang/model_deepseek_v41/detail/operators.h"
#include "sglang/parallel/dep_api.h"

#include <array>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace sglang::deepseek_v41 {

class Session;

inline constexpr int32_t eos_id = 1;
inline constexpr int32_t padding_id = 2;
inline constexpr int32_t row_limit = 32768;
inline constexpr int32_t lane_limit = 24;

struct Settings {
    std::filesystem::path checkpoint = "/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash";
    int32_t device = 0;
    int32_t draft_steps = 5;
    double utilization = decoder_default_gpu_memory_utilization;
    bool model_sampling = true;
    bool trace_batches = false;
    bool force_host_sampling = false;
};

struct Runtime {
    Runtime(Settings config, SglangCapabilityV1 transport, Operators native_ops,
            SglangCapabilityV1 cuda_execution, uint64_t startup_time);

    Settings settings;
    const Operators operators;
    const SglangDepV1& dep;
    void* dep_context;
    const SglangCapabilityV1 execution;
    std::array<int, dep_ranks> devices;
    Tokenizer tokenizer;
    Checkpoint checkpoint;
    std::string checkpoint_path;
    std::string generation_defaults;
    SglangModelProfileV1 profile{};
    uint64_t startup;
    std::mutex session_mutex;
    std::vector<const Session*> sessions;
};

struct NativeConstraint {
    explicit NativeConstraint(std::shared_ptr<const TokenConstraint> constraint);
    SglangModelConstraintV1 handle{};
    std::shared_ptr<const TokenConstraint> value;
};

const NativeConstraint& native_constraint(const SglangModelConstraintV1* handle) noexcept;
size_t memory_budget(size_t capacity, double utilization) noexcept;
Settings read_settings(const SglangPluginArgsV1& args);
SglangStringV1 bytes(std::string_view value) noexcept;
std::string_view view(SglangStringV1 value) noexcept;
int set_model_error(SglangErrorV1* error, int result, std::string_view message) noexcept;
int exception_status(SglangErrorV1* error) noexcept;
int deliver(int result, SglangErrorV1* error) noexcept;
const void* identity(const void* instance) noexcept;
const SglangModelV1& serving_api() noexcept;
const SglangModelDepBatchV1& batch_api() noexcept;

}
