#include "sglang/parallel/client.h"

#include <iostream>
#include <stdexcept>
#include <utility>

namespace sglang::decoder {
namespace {
const SglangParallelV1& api_of(const SglangCapabilityV1& c) {
    const auto* a = static_cast<const SglangParallelV1*>(c.api);
    if (a == nullptr || a->struct_size < sizeof(*a) || a->place == nullptr ||
        a->create == nullptr || a->destroy == nullptr || a->exec == nullptr)
        throw std::invalid_argument("Invalid tensor-parallel capability.");
    return *a;
}
void check_res(int rc, const SglangErrorV1& e, TensorParallel::ThrowCudaError ce) {
    if (rc == 0)
        return;
    if (rc == SGLANG_PARALLEL_INVALID_ARGUMENT)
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
SglangParallelOpV1 mk_op(int32_t kind, std::size_t count = 0) noexcept {
    SglangParallelOpV1 op{};
    return op.kind = kind, op.count = count, op;
}
bool flag_of(const SglangParallelV1* api, unsigned mask, SglangParallelGroupV1* g,
             std::size_t n) noexcept {
    int32_t o = 0;
    SglangErrorV1 e{};
    const auto op = mk_op(SGLANG_PAR_OP_GRAPH_FLAGS, n);
    return api->exec(g, &op, &o, &e) == 0 && (static_cast<unsigned>(o) & mask) != 0;
}
}
bool MnnvlRmsQuantizeRows::supports(int count) {
    return count > 0 && count <= size;
}
std::array<int, 2> TensorParallel::place(const SglangCapabilityV1& cap, int pri, int ranks) {
    std::array<int, 2> o{-1, -1};
    SglangErrorV1 e{};
    return check_res(api_of(cap).place(cap.context, pri, ranks, o.data(), &e), e, nullptr), o;
}
TensorParallel::TensorParallel(const SglangCapabilityV1& cap, ThrowCudaError ce)
    : api_(&api_of(cap)), context_(cap.context), cuda_error_(ce) {
}
std::unique_ptr<TensorParallel> TensorParallel::create(const SglangCapabilityV1& cap,
                                                       const int* devs, int ranks,
                                                       const std::size_t* lim, ThrowCudaError ce) {
    std::unique_ptr<TensorParallel> g(new TensorParallel(cap, ce));
    SglangErrorV1 e{};
    check_res(g->api_->create(g->context_, devs, ranks, lim, &g->group_, &g->info_, &e), e, ce);
    return g;
}
TensorParallel::~TensorParallel() {
    SglangErrorV1 e{};
    if (group_ != nullptr && api_->destroy(context_, std::exchange(group_, nullptr), &e) != 0)
        std::cerr << "sglang parallel destroy failed: " << e.message << '\n';
}
std::int32_t TensorParallel::exec(const SglangParallelOpV1& op) const {
    std::int32_t o = 0;
    SglangErrorV1 e{};
    return check_res(api_->exec(group_, &op, &o, &e), e, cuda_error_), o;
}
int TensorParallel::rank_count() const noexcept {
    return info_.ranks;
}
int TensorParallel::device(int rank) const {
    if (rank < 0 || rank >= info_.ranks)
        throw std::out_of_range("Tensor-parallel rank out of range");
    return info_.devices[rank];
}
void TensorParallel::quiesce() {
    (void)exec(mk_op(SGLANG_PAR_OP_QUIESCE));
}
void TensorParallel::warm_nccl(__nv_bfloat16* const b[], const cudaStream_t s[], std::size_t n) {
    const auto bp = ptrs<void>(b, info_.ranks);
    auto op = mk_op(SGLANG_PAR_OP_WARM_NCCL, n);
    op.buffers = bp.data(), op.streams = s, (void)exec(op);
}
TpAllReduceRoute TensorParallel::allreduce_bf16(__nv_bfloat16* const b[], const cudaStream_t s[],
                                                std::size_t n, std::optional<int> cap_rows,
                                                RecordCapture rec) {
    const auto bp = ptrs<void>(b, info_.ranks);
    const CapCtx t{s, rec};
    const SglangParallelCaptureV1 c{cap_rows.value_or(0), &t, rec != nullptr ? note_cap : nullptr};
    auto op = mk_op(SGLANG_PAR_OP_ALLREDUCE, n);
    op.buffers = bp.data(), op.streams = s, op.capture = &c;
    const auto r = exec(op);
    if (r == SGLANG_PARALLEL_MNNVL_ONESHOT)
        return TpAllReduceRoute::mnnvl_one_shot;
    return r == SGLANG_PARALLEL_MNNVL_TWOSHOT ? TpAllReduceRoute::mnnvl_two_shot
                                              : TpAllReduceRoute::nccl;
}
void TensorParallel::allgather_bf16(const __nv_bfloat16* const in[], __nv_bfloat16* const out[],
                                    const cudaStream_t s[], std::size_t n) {
    const auto ip = ptrs<const void>(in, info_.ranks);
    const auto ob = ptrs<void>(out, info_.ranks);
    auto op = mk_op(SGLANG_PAR_OP_ALLGATHER, n);
    op.buffers = ob.data(), op.inputs = ip.data(), op.streams = s, (void)exec(op);
}
bool TensorParallel::try_rms(__nv_bfloat16* const b[], const cudaStream_t s[],
                             const SglangParallelRmsRowV1* const rows[], int n,
                             const __nv_bfloat16* const gains[], int cap_rows, RecordCapture rec) {
    const auto bp = ptrs<void>(b, info_.ranks);
    const auto gp = ptrs<const void>(gains, info_.ranks);
    const CapCtx t{s, rec};
    const SglangParallelCaptureV1 c{cap_rows, &t, rec != nullptr ? note_cap : nullptr};
    auto op = mk_op(SGLANG_PAR_OP_RMS_QUANTIZE, static_cast<std::size_t>(n));
    op.buffers = bp.data(), op.streams = s, op.rows = rows, op.gains = gp.data(), op.capture = &c;
    return exec(op) != 0;
}
bool TensorParallel::try_allreduce_rms_quantize(__nv_bfloat16* const b[], const cudaStream_t s[],
                                                const MnnvlRmsQuantizeRows rows[],
                                                const __nv_bfloat16* const g[], int cap,
                                                RecordCapture rec) {
    if (info_.ranks != 2 || rows == nullptr || rows[0].count != rows[1].count ||
        rows[0].count > MnnvlRmsQuantizeRows::size)
        return false;
    const SglangParallelRmsRowV1* d[]{rows[0].entries, rows[1].entries};
    return try_rms(b, s, d, rows[0].count, g, cap, rec);
}
template <int W>
bool TensorParallel::try_allreduce_rms_quantize_wide(__nv_bfloat16* const b[],
                                                     const cudaStream_t s[],
                                                     const MnnvlWideRmsQuantizeRows<W> rows[],
                                                     const __nv_bfloat16* const g[], int cap,
                                                     RecordCapture rec) {
    if (info_.ranks != 2 || rows == nullptr || rows[0].count != rows[1].count ||
        rows[0].count <= 0 || rows[0].count > W)
        return false;
    const SglangParallelRmsRowV1* d[]{rows[0].entries, rows[1].entries};
    return try_rms(b, s, d, rows[0].count, g, cap, rec);
}
template bool TensorParallel::try_allreduce_rms_quantize_wide<40>(
    __nv_bfloat16* const[], const cudaStream_t[], const MnnvlWideRmsQuantizeRows<40>[],
    const __nv_bfloat16* const[], int, RecordCapture);
template bool TensorParallel::try_allreduce_rms_quantize_wide<80>(
    __nv_bfloat16* const[], const cudaStream_t[], const MnnvlWideRmsQuantizeRows<80>[],
    const __nv_bfloat16* const[], int, RecordCapture);
bool TensorParallel::supports_mnnvl_oneshot(std::size_t n) const noexcept {
    return flag_of(api_, SGLANG_PARALLEL_ONESHOT, group_, n);
}
bool TensorParallel::supports_mnnvl_twoshot(std::size_t n) const noexcept {
    return flag_of(api_, SGLANG_PARALLEL_TWOSHOT, group_, n);
}
bool TensorParallel::graph_eligible() const noexcept {
    return flag_of(api_, SGLANG_PARALLEL_GRAPH, group_, 0);
}
bool TensorParallel::fused_graph_eligible() const noexcept {
    return flag_of(api_, SGLANG_PARALLEL_FUSED_GRAPH, group_, 0);
}
void TensorParallel::record_fused_graph_replay(int rows, int collectives, int two_shot) {
    const std::array<int, 3> a{rows, collectives, two_shot};
    auto op = mk_op(SGLANG_PAR_OP_RECORD_REPLAY, static_cast<std::size_t>(a[0]));
    op.arg1 = a[1], op.arg2 = a[2], (void)exec(op);
}
void TensorParallel::fail_fused_graph_replay() noexcept {
    SglangErrorV1 e{};
    const auto op = mk_op(SGLANG_PAR_OP_FAIL_REPLAY);
    (void)api_->exec(group_, &op, nullptr, &e);
}
void TensorParallel::snapshot_transport(TpArCounters& out) const {
    SglangParallelCounterInfoV1 info{};
    SglangParallelRankCountersV1 raw[SGLANG_PARALLEL_MAX_RANKS]{};
    auto op = mk_op(SGLANG_PAR_OP_SNAPSHOT);
    op.info = &info, op.ranks = raw, (void)exec(op);
    out = {info.ranks, info.mnnvl_built != 0, info.mnnvl_active != 0, {raw, raw + info.ranks}, {}};
}
}
