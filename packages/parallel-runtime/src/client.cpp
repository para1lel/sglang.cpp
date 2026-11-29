#include "sglang/parallel/client.h"

#include <iostream>
#include <stdexcept>
#include <utility>

namespace sglang::decoder {
namespace {

const SglangParallelV1& parallel_api(const SglangCapabilityV1& capability) {
    const auto* api = static_cast<const SglangParallelV1*>(capability.api);
    if (api == nullptr || api->struct_size < sizeof(*api) || api->place == nullptr ||
        api->create == nullptr || api->quiesce == nullptr || api->destroy == nullptr ||
        api->warm_nccl == nullptr || api->allreduce_bf16 == nullptr ||
        api->allgather_bf16 == nullptr || api->broadcast_int32 == nullptr ||
        api->try_allreduce_rms_quantize == nullptr || api->graph_flags == nullptr ||
        api->record_fused_graph_replay == nullptr || api->fail_fused_graph_replay == nullptr ||
        api->snapshot_transport == nullptr)
        throw std::invalid_argument("Invalid tensor-parallel capability.");
    return *api;
}

void check_result(int result, const SglangErrorV1& error,
                  TensorParallel::ThrowCudaError cuda_error) {
    if (result == 0)
        return;
    if (result == SGLANG_PARALLEL_INVALID_ARGUMENT)
        throw std::invalid_argument(error.message);
    if (result > 0 && cuda_error != nullptr)
        cuda_error(result, error.message);
    throw std::runtime_error(error.message);
}

template <typename Value, typename Pointer>
std::array<Value*, SGLANG_PARALLEL_MAX_RANKS> rank_pointers(Pointer* const* source, int ranks) {
    if (source == nullptr)
        throw std::invalid_argument("Missing tensor-parallel rank buffers");
    std::array<Value*, SGLANG_PARALLEL_MAX_RANKS> result{};
    for (int rank = 0; rank < ranks; ++rank)
        result[rank] = source[rank];
    return result;
}

struct CaptureTarget {
    const cudaStream_t* streams;
    TensorParallel::RecordCapture record;
};

void record_capture(const void* context, int32_t two_shot) noexcept {
    const auto& target = *static_cast<const CaptureTarget*>(context);
    target.record(target.streams[0], two_shot != 0);
}

SglangParallelCaptureV1 capture_binding(int rows, const CaptureTarget& target) {
    return {rows, &target, target.record != nullptr ? record_capture : nullptr};
}

int start_snapshot(void* context, const SglangParallelCounterInfoV1* info,
                   const SglangParallelRankCountersV1* counters) noexcept {
    try {
        auto& out = *static_cast<TpArCounters*>(context);
        if (info->ranks < 1 || info->ranks > SGLANG_PARALLEL_MAX_RANKS || counters == nullptr)
            return 1;
        out.ranks = info->ranks;
        out.mnnvl_built = info->mnnvl_built != 0;
        out.mnnvl_active = info->mnnvl_active != 0;
        out.per_rank.assign(counters, counters + info->ranks);
        out.widths.reserve(info->widths);
        return 0;
    } catch (...) {
        return 1;
    }
}

int add_width(void* context, const SglangParallelWidthCountersV1* counters) noexcept {
    try {
        auto& out = *static_cast<TpArCounters*>(context);
        auto& entry = out.widths.emplace_back();
        entry.width = counters->width;
        entry.mnnvl_calls_total.assign(counters->mnnvl_calls_total,
                                       counters->mnnvl_calls_total + out.ranks);
        entry.nccl_calls_total.assign(counters->nccl_calls_total,
                                      counters->nccl_calls_total + out.ranks);
        entry.bytes_payload_total.assign(counters->bytes_payload_total,
                                         counters->bytes_payload_total + out.ranks);
        return 0;
    } catch (...) {
        return 1;
    }
}

}

std::array<int, 2> TensorParallel::place(const SglangCapabilityV1& capability, int primary,
                                         int ranks) {
    std::array<int, SGLANG_PARALLEL_MAX_RANKS> placement{-1, -1};
    SglangErrorV1 error{};
    const int result = parallel_api(capability)
                           .place(capability.context, primary, ranks, placement.data(), &error);
    check_result(result, error, nullptr);
    return placement;
}

TensorParallel::TensorParallel(const SglangCapabilityV1& capability, ThrowCudaError cuda_error)
    : api_(&parallel_api(capability)), context_(capability.context), cuda_error_(cuda_error) {
}

std::unique_ptr<TensorParallel> TensorParallel::create(const SglangCapabilityV1& capability,
                                                       const int* devices, int ranks,
                                                       const std::size_t* workspace_limits,
                                                       ThrowCudaError cuda_error) {
    auto group = std::unique_ptr<TensorParallel>(new TensorParallel(capability, cuda_error));
    SglangErrorV1 error{};
    const int result = group->api_->create(group->context_, devices, ranks, workspace_limits,
                                           &group->group_, &group->info_, &error);
    group->require(result, error);
    return group;
}

TensorParallel::~TensorParallel() {
    if (group_ == nullptr)
        return;
    SglangErrorV1 error{};
    if (api_->destroy(context_, group_, &error) != 0)
        std::cerr << "Tensor-parallel teardown retained resources: " << error.message << '\n';
}

void TensorParallel::require(int result, const SglangErrorV1& error) const {
    check_result(result, error, cuda_error_);
}

int TensorParallel::rank_count() const noexcept {
    return info_.ranks;
}

int TensorParallel::device(int rank) const {
    if (rank < 0 || rank >= rank_count())
        throw std::invalid_argument("TensorParallel::device requires a rank of the group.");
    return info_.devices[rank];
}

void TensorParallel::quiesce() {
    SglangErrorV1 error{};
    require(api_->quiesce(group_, &error), error);
}

void TensorParallel::warm_nccl(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                               std::size_t count) {
    const auto values = rank_pointers<void>(buffers, rank_count());
    SglangErrorV1 error{};
    require(api_->warm_nccl(group_, values.data(), streams, count, &error), error);
}

TpAllReduceRoute TensorParallel::allreduce_bf16(__nv_bfloat16* const buffers[],
                                                const cudaStream_t streams[], std::size_t count,
                                                std::optional<int> capture_rows,
                                                RecordCapture record) {
    const auto values = rank_pointers<void>(buffers, rank_count());
    const CaptureTarget target{streams, record};
    const auto capture = capture_binding(capture_rows.value_or(0), target);
    SglangErrorV1 error{};
    int32_t route = 0;
    require(api_->allreduce_bf16(group_, values.data(), streams, count, &capture, &route, &error),
            error);
    return static_cast<TpAllReduceRoute>(route);
}

void TensorParallel::allgather_bf16(const __nv_bfloat16* const input[],
                                    __nv_bfloat16* const output[], const cudaStream_t streams[],
                                    std::size_t rank_elements) {
    const auto sources = rank_pointers<const void>(input, rank_count());
    const auto destinations = rank_pointers<void>(output, rank_count());
    SglangErrorV1 error{};
    require(api_->allgather_bf16(group_, sources.data(), destinations.data(), streams,
                                 rank_elements, &error),
            error);
}

void TensorParallel::broadcast_int32(std::int32_t* const buffers[], const cudaStream_t streams[],
                                     std::size_t count, int root) {
    SglangErrorV1 error{};
    require(api_->broadcast_int32(group_, buffers, streams, count, root, &error), error);
}

bool TensorParallel::try_rms(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                             const SglangParallelRmsRowV1* const rows[], int row_count,
                             const __nv_bfloat16* const gains[], int capture_rows,
                             RecordCapture record) {
    const auto values = rank_pointers<void>(buffers, rank_count());
    const auto weights = rank_pointers<const void>(gains, rank_count());
    const CaptureTarget target{streams, record};
    const auto capture = capture_binding(capture_rows, target);
    int32_t submitted = 0;
    SglangErrorV1 error{};
    require(api_->try_allreduce_rms_quantize(group_, values.data(), streams, rows, weights.data(),
                                             row_count, &capture, &submitted, &error),
            error);
    return submitted != 0;
}

bool TensorParallel::try_allreduce_rms_quantize(__nv_bfloat16* const buffers[],
                                                const cudaStream_t streams[],
                                                const MnnvlRmsQuantizeRows rows[],
                                                const __nv_bfloat16* const gains[],
                                                int capture_rows, RecordCapture record) {
    if (rank_count() != 2 || rows == nullptr || rows[0].count != rows[1].count ||
        rows[0].count > MnnvlRmsQuantizeRows::size)
        return false;
    const SglangParallelRmsRowV1* descriptors[]{rows[0].entries, rows[1].entries};
    return try_rms(buffers, streams, descriptors, rows[0].count, gains, capture_rows, record);
}

template <int Width>
bool TensorParallel::try_allreduce_rms_quantize_wide(__nv_bfloat16* const buffers[],
                                                     const cudaStream_t streams[],
                                                     const MnnvlWideRmsQuantizeRows<Width> rows[],
                                                     const __nv_bfloat16* const gains[],
                                                     int capture_rows, RecordCapture record) {
    if (rank_count() != 2 || rows == nullptr)
        return false;
    const SglangParallelRmsRowV1* descriptors[]{rows[0].entries, rows[1].entries};
    return try_rms(buffers, streams, descriptors, Width, gains, capture_rows, record);
}

template bool TensorParallel::try_allreduce_rms_quantize_wide<40>(
    __nv_bfloat16* const[], const cudaStream_t[], const MnnvlWideRmsQuantizeRows<40>[],
    const __nv_bfloat16* const[], int, RecordCapture);
template bool TensorParallel::try_allreduce_rms_quantize_wide<80>(
    __nv_bfloat16* const[], const cudaStream_t[], const MnnvlWideRmsQuantizeRows<80>[],
    const __nv_bfloat16* const[], int, RecordCapture);

bool TensorParallel::supports_mnnvl_oneshot(std::size_t count) const noexcept {
    return (api_->graph_flags(group_, count) & SGLANG_PARALLEL_ONESHOT) != 0;
}

bool TensorParallel::supports_mnnvl_twoshot(std::size_t count) const noexcept {
    return (api_->graph_flags(group_, count) & SGLANG_PARALLEL_TWOSHOT) != 0;
}

bool TensorParallel::graph_eligible() const noexcept {
    return (api_->graph_flags(group_, 0) & SGLANG_PARALLEL_GRAPH) != 0;
}

bool TensorParallel::fused_graph_eligible() const noexcept {
    return (api_->graph_flags(group_, 0) & SGLANG_PARALLEL_FUSED_GRAPH) != 0;
}

void TensorParallel::record_fused_graph_replay(int rows, int collectives, int two_shot) {
    SglangErrorV1 error{};
    require(api_->record_fused_graph_replay(group_, rows, collectives, two_shot, &error), error);
}

void TensorParallel::fail_fused_graph_replay() noexcept {
    api_->fail_fused_graph_replay(group_);
}

void TensorParallel::snapshot_transport(TpArCounters& out) const {
    TpArCounters snapshot;
    const SglangParallelCounterSinkV1 sink{&snapshot, start_snapshot, add_width};
    SglangErrorV1 error{};
    if (api_->snapshot_transport(group_, &sink, &error) != 0)
        throw std::runtime_error(error.message);
    out = std::move(snapshot);
}

}
