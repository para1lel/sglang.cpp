#include "sglang/runtime/backend/tensor_parallel.h"

#include "sglang/json.h"
#include "sglang/runtime/backend/cuda_resources.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace sglang::decoder {
namespace {

constexpr int32_t kHiddenWidth = 5120;
constexpr int32_t kInvalidArg = -2;

const SglangGpuRuntimeV2& api_of(const SglangCapabilityV1& c) {
    return gpu_runtime_api(c);
}

void check_res(int32_t rc, const SglangErrorV1& e, TensorParallel::ThrowCudaError ce) {
    if (rc == 0)
        return;
    if (rc == kInvalidArg)
        throw std::invalid_argument(e.message);
    if (rc > 0 && ce != nullptr)
        ce(rc, e.message);
    throw std::runtime_error(e.message);
}

template <typename V, typename P> std::array<V*, 2> ptrs(P* const* s, int n) {
    if (s == nullptr)
        throw std::invalid_argument("Missing tensor-parallel rank buffers");
    return {n > 0 ? s[0] : nullptr, n > 1 ? s[1] : nullptr};
}

struct CapCtx {
    const cudaStream_t* s;
    TensorParallel::RecordCapture r;
};

void note_cap(const void* c, int32_t ts) noexcept {
    const auto& t = *static_cast<const CapCtx*>(c);
    t.r(t.s[0], ts != 0);
}

bool flag_of(const SglangGpuRuntimeV2* api, void* ctx, uint32_t mask, SglangGpuCommGroupV2* g,
             std::size_t n) noexcept {
    int32_t o = 0;
    SglangErrorV1 e{};
    const auto arg = static_cast<std::int64_t>(n);
    return api->control(ctx, g, SGLANG_GPU_CTRL_GRAPH_FLAGS, &arg, 1, nullptr, nullptr, &o, &e) ==
               0 &&
           (static_cast<uint32_t>(o) & mask) != 0U;
}

std::uint64_t json_u64(const json::Object& o, std::string_view k) {
    if (const auto* v = json::get(o, k)) {
        if (const auto u = v->unsigned_integer())
            return *u;
        if (const auto s = v->signed_integer(); s && *s >= 0)
            return static_cast<std::uint64_t>(*s);
    }
    return 0;
}

}

bool MnnvlRmsQuantizeRows::supports(int count) {
    return count > 0 && count <= size;
}

std::array<int, 2> TensorParallel::place(const SglangCapabilityV1& cap, int pri, int ranks) {
    std::array<int, 2> o{-1, -1};
    SglangErrorV1 e{};
    check_res(api_of(cap).comm->place(cap.context, SGLANG_GPU_COMM_TP, pri, ranks, o.data(), &e), e,
              nullptr);
    return o;
}

TensorParallel::TensorParallel(const SglangCapabilityV1& cap, ThrowCudaError ce)
    : api_(&api_of(cap)), context_(cap.context), cuda_error_(ce) {
}

std::unique_ptr<TensorParallel> TensorParallel::create(const SglangCapabilityV1& cap,
                                                       const int* devs, int ranks,
                                                       const std::size_t* lim, ThrowCudaError ce) {
    if (devs == nullptr || (ranks != 1 && ranks != 2))
        throw std::invalid_argument("Tensor-parallel create requires 1 or 2 devices");
    std::unique_ptr<TensorParallel> g(new TensorParallel(cap, ce));
    SglangErrorV1 e{};
    check_res(
        g->api_->comm->create(g->context_, SGLANG_GPU_COMM_TP, devs, ranks, lim, &g->group_, &e), e,
        ce);
    g->ranks_ = ranks;
    g->devices_ = {devs[0], ranks > 1 ? devs[1] : -1};
    return g;
}

TensorParallel::~TensorParallel() {
    SglangErrorV1 e{};
    if (group_ != nullptr && api_->comm->destroy(context_, std::exchange(group_, nullptr), &e) != 0)
        std::cerr << "sglang parallel destroy failed: " << e.message << '\n';
}

int TensorParallel::rank_count() const noexcept {
    return ranks_;
}

int TensorParallel::device(int rank) const {
    if (rank < 0 || rank >= ranks_)
        throw std::out_of_range("Tensor-parallel rank out of range");
    return devices_[rank];
}

void TensorParallel::quiesce() {
    SglangErrorV1 e{};
    check_res(api_->control(context_, group_, SGLANG_GPU_CTRL_QUIESCE_GROUP, nullptr, 0, nullptr,
                            nullptr, nullptr, &e),
              e, cuda_error_);
}

void TensorParallel::warm_nccl(__nv_bfloat16* const b[], const cudaStream_t s[], std::size_t n) {
    const auto bp = ptrs<void>(b, ranks_);
    int32_t route = 0;
    SglangErrorV1 e{};
    check_res(api_->comm->allreduce_bf16(group_, bp.data(), s, n, SGLANG_GPU_AR_FORCE_NCCL, nullptr,
                                         &route, &e),
              e, cuda_error_);
}

TpAllReduceRoute TensorParallel::allreduce_bf16(__nv_bfloat16* const b[], const cudaStream_t s[],
                                                std::size_t n, std::optional<int> cap_rows,
                                                RecordCapture rec) {
    const auto bp = ptrs<void>(b, ranks_);
    const CapCtx t{s, rec};
    const SglangGpuCaptureV2 c{cap_rows.value_or(0), &t, rec != nullptr ? note_cap : nullptr};
    int32_t route = SGLANG_GPU_COMM_ROUTE_NCCL;
    SglangErrorV1 e{};
    check_res(
        api_->comm->allreduce_bf16(group_, bp.data(), s, n, SGLANG_GPU_AR_NONE, &c, &route, &e), e,
        cuda_error_);
    if (route == SGLANG_GPU_COMM_ROUTE_MNNVL_ONESHOT)
        return TpAllReduceRoute::mnnvl_one_shot;
    return route == SGLANG_GPU_COMM_ROUTE_MNNVL_TWOSHOT ? TpAllReduceRoute::mnnvl_two_shot
                                                        : TpAllReduceRoute::nccl;
}

void TensorParallel::allgather_bf16(const __nv_bfloat16* const in[], __nv_bfloat16* const out[],
                                    const cudaStream_t s[], std::size_t n) {
    const auto ip = ptrs<const void>(in, ranks_);
    const auto ob = ptrs<void>(out, ranks_);
    SglangErrorV1 e{};
    check_res(
        api_->comm->allgather(group_, ip.data(), ob.data(), s, n, SGLANG_GPU_COMM_DTYPE_BF16, &e),
        e, cuda_error_);
}

bool TensorParallel::try_rms(__nv_bfloat16* const b[], const cudaStream_t s[],
                             const SglangGpuRmsRowV2* const rows[], int n,
                             const __nv_bfloat16* const gains[], int cap_rows, RecordCapture rec) {
    const auto bp = ptrs<void>(b, ranks_);
    const auto gp = ptrs<const void>(gains, ranks_);
    const CapCtx t{s, rec};
    const SglangGpuCaptureV2 c{cap_rows, &t, rec != nullptr ? note_cap : nullptr};
    int32_t fused = 0;
    SglangErrorV1 e{};
    check_res(api_->comm->allreduce_rms_quantize(group_, bp.data(), rows, gp.data(), s,
                                                 static_cast<std::size_t>(n), kHiddenWidth, &c,
                                                 &fused, &e),
              e, cuda_error_);
    return fused != 0;
}

bool TensorParallel::try_allreduce_rms_quantize(__nv_bfloat16* const b[], const cudaStream_t s[],
                                                const MnnvlRmsQuantizeRows rows[],
                                                const __nv_bfloat16* const g[], int cap,
                                                RecordCapture rec) {
    if (ranks_ != 2 || rows == nullptr || rows[0].count != rows[1].count ||
        rows[0].count > MnnvlRmsQuantizeRows::size)
        return false;
    const SglangGpuRmsRowV2* d[]{rows[0].entries, rows[1].entries};
    return try_rms(b, s, d, rows[0].count, g, cap, rec);
}

template <int W>
bool TensorParallel::try_allreduce_rms_quantize_wide(__nv_bfloat16* const b[],
                                                     const cudaStream_t s[],
                                                     const MnnvlWideRmsQuantizeRows<W> rows[],
                                                     const __nv_bfloat16* const g[], int cap,
                                                     RecordCapture rec) {
    if (ranks_ != 2 || rows == nullptr || rows[0].count != rows[1].count || rows[0].count <= 0 ||
        rows[0].count > W)
        return false;
    const SglangGpuRmsRowV2* d[]{rows[0].entries, rows[1].entries};
    return try_rms(b, s, d, rows[0].count, g, cap, rec);
}

template bool TensorParallel::try_allreduce_rms_quantize_wide<40>(
    __nv_bfloat16* const[], const cudaStream_t[], const MnnvlWideRmsQuantizeRows<40>[],
    const __nv_bfloat16* const[], int, RecordCapture);
template bool TensorParallel::try_allreduce_rms_quantize_wide<80>(
    __nv_bfloat16* const[], const cudaStream_t[], const MnnvlWideRmsQuantizeRows<80>[],
    const __nv_bfloat16* const[], int, RecordCapture);

bool TensorParallel::supports_mnnvl_oneshot(std::size_t n) const noexcept {
    return flag_of(api_, context_, SGLANG_GPU_GRAPH_FLAG_ONESHOT, group_, n);
}

bool TensorParallel::supports_mnnvl_twoshot(std::size_t n) const noexcept {
    return flag_of(api_, context_, SGLANG_GPU_GRAPH_FLAG_TWOSHOT, group_, n);
}

bool TensorParallel::graph_eligible() const noexcept {
    return flag_of(api_, context_, SGLANG_GPU_GRAPH_FLAG_GRAPH, group_, 0);
}

bool TensorParallel::fused_graph_eligible() const noexcept {
    return flag_of(api_, context_, SGLANG_GPU_GRAPH_FLAG_FUSED, group_, 0);
}

void TensorParallel::record_fused_graph_replay(int rows, int collectives, int two_shot) {
    const std::array<std::int64_t, 3> a{rows, collectives, two_shot};
    SglangErrorV1 e{};
    check_res(api_->control(context_, group_, SGLANG_GPU_CTRL_RECORD_REPLAY, a.data(), a.size(),
                            nullptr, nullptr, nullptr, &e),
              e, cuda_error_);
}

void TensorParallel::fail_fused_graph_replay() noexcept {
    SglangErrorV1 e{};
    (void)api_->control(context_, group_, SGLANG_GPU_CTRL_FAIL_REPLAY, nullptr, 0, nullptr, nullptr,
                        nullptr, &e);
}

void TensorParallel::snapshot_transport(TpArCounters& out) const {
    std::string raw;
    const auto sink = +[](void* ctx, SglangStringV1 data) noexcept -> int {
        try {
            static_cast<std::string*>(ctx)->append(data.data, data.size);
            return 0;
        } catch (...) {
            return 1;
        }
    };
    SglangErrorV1 e{};
    check_res(api_->control(context_, group_, SGLANG_GPU_CTRL_COUNTERS_JSON, nullptr, 0, sink, &raw,
                            nullptr, &e),
              e, cuda_error_);
    const auto parsed = json::parse(raw);
    const auto* root = parsed.object();
    if (root == nullptr)
        throw std::runtime_error("Invalid TP AR counters JSON");
    out = {};
    out.ranks = static_cast<int>(json_u64(*root, "ranks"));
    out.mnnvl_built = json::get_boolean(*root, "mnnvl_built").value_or(false);
    out.mnnvl_active = json::get_boolean(*root, "mnnvl_active").value_or(false);
    if (const auto* arr = json::get(*root, "per_rank"); arr != nullptr && arr->array() != nullptr) {
        for (const auto& item : *arr->array()) {
            const auto* o = item.object();
            if (o == nullptr)
                continue;
            out.per_rank.push_back({
                json_u64(*o, "ar_calls_total"),
                json_u64(*o, "ar_mnnvl_oneshot_total"),
                json_u64(*o, "ar_mnnvl_twoshot_total"),
                json_u64(*o, "ar_nccl_total"),
                json_u64(*o, "ar_fallback_disabled_total"),
                json_u64(*o, "ar_fallback_setup_unavailable_total"),
                json_u64(*o, "ar_fallback_oversize_total"),
                json_u64(*o, "ar_fallback_capture_mismatch_total"),
                json_u64(*o, "ar_fallback_unaligned_total"),
                json_u64(*o, "ar_fallback_after_error_total"),
                json_u64(*o, "ar_vendor_failed_total"),
                json_u64(*o, "ar_bytes_payload_total"),
                json_u64(*o, "ar_bytes_aggregated_total"),
            });
        }
    }
}

}
