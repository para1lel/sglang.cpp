#include "sglang/decoder_internal.h"
#include "sglang/runtime/backend/device_arena.h"

#include <cstdio>
#include <numeric>
#include <type_traits>

namespace sglang::decoder {
namespace {

template <typename T> void zero(T* buf, std::size_t n, cudaStream_t stream) {
    zero_cuda_async(buf, n * sizeof(T), stream, "Reset request state");
}

int pages_for(int cap) {
    return (cap + mxfp8_page_size - 1) / mxfp8_page_size;
}

std::size_t kv_bytes(int pages, int kv_heads) {
    return 2 * static_cast<std::size_t>(full_attention_layers) * pages *
           (gqa_payload_bytes_per_page(kv_heads) + gqa_scale_bytes_per_page(kv_heads));
}

std::array<Mxfp8KvCache, full_attention_layers> allocate_kv(Allocations& mem, int pages,
                                                            int heads) {
    const auto pl = pages * gqa_payload_bytes_per_page(heads);
    const auto sl = pages * gqa_scale_bytes_per_page(heads);
    const auto pb = full_attention_layers * pl;
    const auto sb = full_attention_layers * sl;
    auto* k = mem.allocate_cache<std::uint8_t>(kv_bytes(pages, heads));
    auto* v = k + pb;
    auto* ks = v + pb;
    auto* vs = ks + sb;
    std::array<Mxfp8KvCache, full_attention_layers> out;
    for (int i = 0; i < full_attention_layers; ++i)
        out[i] = {k + (i * pl), v + (i * pl), ks + (i * sl), vs + (i * sl), pages, heads};
    return out;
}

template <typename Shape> struct ReplayStorage {
    static constexpr auto rows = static_cast<std::size_t>(gdn_replay_ssm::capacity);
    static constexpr std::size_t keys = rows * Shape::qk_width;
    static constexpr std::size_t updates = rows * Shape::value_width;
    static constexpr std::size_t floats = keys + updates + (rows * Shape::value_heads);
    static constexpr std::size_t raw = rows * Shape::qkv_width;
    static constexpr std::size_t bytes =
        gdn_layers *
        ((floats * sizeof(float)) + (raw * sizeof(Bf16)) + sizeof(gdn_replay_ssm::Cursor));

    static void allocate(Request& r) {
        auto* h = r.memory.allocate<float>(gdn_layers * floats);
        auto* raw_rows = r.memory.allocate<Bf16>(gdn_layers * raw);
        auto* cur = static_cast<gdn_replay_ssm::Cursor*>(
            r.memory.allocate_elements(gdn_layers, sizeof(gdn_replay_ssm::Cursor)));
        for (std::size_t l = 0; l < gdn_layers; ++l) {
            auto* lh = h + (l * floats);
            r.gdn_replay[l] = {
                r.states[l], lh, lh + keys, lh + keys + updates, raw_rows + (l * raw), cur + l,
            };
        }
    }
};

std::size_t request_resident_bytes(int prompt, int out, const DecoderOptions& opt,
                                   const RequestMemoryBudget& rank, bool pooled) {
    const bool loc = rank.kv_heads != mxfp8_kv_heads;
    const auto hist = loc ? gdn_local_history_elements : gdn_history_elements;
    const auto st = loc ? gdn_local_state_elements : gdn_state_elements;
    const auto replay = loc ? ReplayStorage<GdnLocal>::bytes : ReplayStorage<GdnFull>::bytes;
    const auto gdn = gdn_layers * ((hist * sizeof(Bf16)) + (st * sizeof(float)));
    constexpr auto ws = std::size_t{16} * 1024 * 1024;
    const bool scoring = opt.score_prompt || opt.label_token_ids != nullptr;
    const int pages = pages_for(prompt + std::max(out, static_cast<int>(scoring)) - 1);
    const auto tbl = pages * sizeof(std::int32_t);
    const auto tkv = pooled ? 0 : kv_bytes(pages, rank.kv_heads);
    const auto draft = opt.mtp_steps != 0 ? (tkv / full_attention_layers) + tbl + ws : 0;
    return tkv + tbl + gdn + replay + ws + draft +
           (reserved_verification_rows(out, opt.mtp_steps) * ws) + rank.extra_bytes;
}

int limit_resident_output(int prompt, const DecoderOptions& opt, const RequestMemoryBudget* first,
                          const RequestMemoryBudget* last, bool pooled) {
    const auto fits = [&](int out) {
        return std::all_of(first, last, [&](const auto& r) {
            return request_resident_bytes(prompt, out, opt, r, pooled) <= r.capacity;
        });
    };
    int out = opt.max_new_tokens;
    if (opt.incremental_kv) {
        int lo = 0;
        while (lo < out) {
            const int mid = lo + ((out - lo + 1) / 2);
            if (fits(mid))
                lo = mid;
            else
                out = mid - 1;
        }
    }
    if ((out == 0 && ((!opt.score_prompt && !opt.label_token_ids) || opt.max_new_tokens > 0)) ||
        !fits(out))
        throw DecoderCapacityError("Prompt and output budget exceed resident decoder capacity",
                                   false);
    return out;
}

bool has_resident_headroom(const RequestMemoryBudget& rank, std::size_t bytes) {
    auto* ret = rank.retired;
    const auto arena = DeviceArena::current(rank.device);
    const auto headroom = [&] {
        const auto unavail = ret ? ret->unavailable_bytes() : 0;
        return rank.capacity - std::min(rank.capacity, rank.charged + unavail);
    };
    const auto free_after = [](std::size_t f) { return f - std::min(f, decoder_shared_reserve); };
    const auto free = arena->available_bytes();
    const auto avail = headroom();
    const auto reusable = (ret != nullptr) ? ret->bytes() : 0;
    if (bytes <= avail && bytes <= free_after(free) && reusable <= avail - bytes)
        return true;
    if ((ret != nullptr) &&
        ((bytes <= avail && bytes <= free_after(free + reusable)) || ret->pending_bytes() != 0)) {
        ret->clear();
        return bytes <= headroom() && bytes <= free_after(arena->available_bytes());
    }
    return false;
}
}

void validate_batch_options(const DecoderBatchOptions& o) {
    if (o.max_lanes < 1 || o.max_lanes > decoder_batch_max_lanes)
        throw std::invalid_argument("Invalid decoder batch capacity");
    if (o.prefix_gqa_pages < 0 || o.prefix_gdn_slots < 0)
        throw std::invalid_argument("Invalid resident prefix pool capacity");
    if (o.max_num_batched_tokens < 0 || o.max_num_batched_tokens > decoder_batch_max_step_tokens)
        throw std::invalid_argument("Invalid decoder batch step budget");
}

int reserved_verification_rows(int out, int mtp) {
    return mtp != 0 && out > 1 ? std::min(mtp + 1, out - 1) : 0;
}

std::array<std::size_t, 2> reserve_request_memory(DecoderOptions& req, int prompt,
                                                  const std::array<RequestMemoryBudget, 2>& ranks,
                                                  int nr, bool pooled) {
    const int out = limit_resident_output(prompt, req, ranks.begin(), ranks.begin() + nr, pooled);
    std::array<std::size_t, 2> charges{};
    for (int i = 0; i < nr; ++i) {
        const auto bytes = request_resident_bytes(prompt, out, req, ranks[i], pooled);
        if (!has_resident_headroom(ranks[i], bytes))
            throw DecoderCapacityError("Insufficient free resident decoder memory. Retry later.",
                                       true);
        charges[i] = bytes;
    }
    req.max_new_tokens = out;
    req.min_new_tokens = std::min(req.min_new_tokens, out);
    req.incremental_kv = false;
    return charges;
}

constinit const QwenAllocations::StreamStorage QwenAllocations::transfer_storage_{
    sizeof(TransferBuffers),
    [](void* s) noexcept { std::construct_at(static_cast<TransferBuffers*>(s)); },
    [](void* s) noexcept { *static_cast<TransferBuffers*>(s) = {}; },
    [](void* s) noexcept { static_cast<TransferBuffers*>(s)->~TransferBuffers(); },
};

QwenAllocations::QwenAllocations(int dev, RequestBlockCache* cache)
    : Allocations(dev, cache, transfer_storage_) {
    static_assert(alignof(TransferBuffers) <= alignof(std::max_align_t));
    static_assert(std::is_nothrow_default_constructible_v<TransferBuffers>);
    static_assert(std::is_nothrow_move_assignable_v<TransferBuffers>);
}

TransferBuffers& QwenAllocations::transfers() noexcept {
    return *static_cast<TransferBuffers*>(stream_storage());
}

template <> TextLogitCandidate* Allocations::allocate<TextLogitCandidate>(std::size_t count) {
    return static_cast<TextLogitCandidate*>(allocate_elements(count, sizeof(TextLogitCandidate)));
}
template <> DecoderLogitBias* Allocations::allocate<DecoderLogitBias>(std::size_t count) {
    return static_cast<DecoderLogitBias*>(allocate_elements(count, sizeof(DecoderLogitBias)));
}
template <> MropePosition* Allocations::allocate<MropePosition>(std::size_t count) {
    return static_cast<MropePosition*>(allocate_elements(count, sizeof(MropePosition)));
}
template <> BatchDecodeBinding* Allocations::allocate<BatchDecodeBinding>(std::size_t count) {
    return static_cast<BatchDecodeBinding*>(allocate_elements(count, sizeof(BatchDecodeBinding)));
}

std::shared_ptr<const DecoderTokenLogprobs>
collect_generated_logprobs(const GeneratedLogprobReadback& row, int top) {
    if (row.selected.token_id < 0)
        throw DecoderSamplingError();
    return std::make_shared<DecoderTokenLogprobs>(
        DecoderTokenLogprobs{row.selected, {row.alternatives, row.alternatives + top}});
}

Workspace::Workspace() noexcept = default;

Workspace::Workspace(Allocations& a, Bf16* v_attn, TextLogitCandidate* v_win)
    : hidden(a.allocate<Bf16>(hidden_size)), normalized(a.allocate<Bf16>(hidden_size)),
      residual(a.allocate<Bf16>(hidden_size)), projected_attention(a.allocate<Bf16>(hidden_size)),
      attention((v_attn != nullptr) ? v_attn : a.allocate<Bf16>(text_gqa_q_width)),
      mlp_gate(a.allocate<Bf16>(intermediate_size)), mlp_up(a.allocate<Bf16>(intermediate_size)),
      q_gate(a.allocate<Bf16>(text_gqa_q_gate_width)), keys(a.allocate<Bf16>(text_gqa_kv_width)),
      values(a.allocate<Bf16>(text_gqa_kv_width)), rope_queries(a.allocate<Bf16>(text_gqa_q_width)),
      rope_keys(a.allocate<Bf16>(text_gqa_kv_width)),
      gdn_qkv((v_attn != nullptr) ? nullptr : a.allocate<Bf16>(text_gdn_qkv_width)),
      gdn_z((v_attn != nullptr) ? nullptr : a.allocate<Bf16>(text_gdn_value_width)),
      gdn_b((v_attn != nullptr) ? nullptr : a.allocate<Bf16>(text_gdn_value_heads)),
      gdn_a((v_attn != nullptr) ? nullptr : a.allocate<Bf16>(text_gdn_value_heads)),
      gdn_scratch((v_attn != nullptr)
                      ? nullptr
                      : a.allocate<Bf16>(text_gdn_workspace_bytes(1) / sizeof(Bf16))),
      logits(reinterpret_cast<Bf16*>(a.allocate<std::byte>(vocab_size * sizeof(Bf16)))),
      activation{
          a.allocate<std::uint8_t>(intermediate_size),
          a.allocate<float>(text_fp8_group_count(intermediate_size)),
      },
      argmax_scratch(a.allocate<TextLogitCandidate>(text_argmax_scratch_count(vocab_size))),
      argmax((v_win != nullptr) ? v_win : a.allocate<TextLogitCandidate>(1)) {
    static_assert(text_gqa_q_width == text_gdn_value_width);
}

ExactGqaWorkspace Workspace::gqa_scores(int cap) const {
    constexpr std::size_t bpp =
        static_cast<std::size_t>(mxfp8_page_size) * mxfp8_query_heads * sizeof(float);
    constexpr int sp = vocab_size * sizeof(Bf16) / bpp;
    return {reinterpret_cast<float*>(logits), std::min(cap, sp * mxfp8_page_size)};
}

BatchGraphScratch::BatchGraphScratch(int dev)
    : memory(dev), device_bindings(static_cast<BatchGraphBindings*>(
                       memory.allocate_elements(1, sizeof(BatchGraphBindings)))),
      device_(dev) {
    void* host = nullptr;
    check(cudaMallocHost(&host, sizeof(BatchGraphBindings)), "Allocate batch decode bindings");
    host_bindings = std::shared_ptr<BatchGraphBindings>(
        ::new (host) BatchGraphBindings(), [](BatchGraphBindings* b) { cudaFreeHost(b); });
}

void BatchGraphScratch::prepare(int lanes) {
    if (lanes <= prepared_lanes)
        return;
    auto added = std::make_unique<Allocations>(device_);
    try {
        for (int l = prepared_lanes; l < lanes; ++l)
            work[l].emplace(*added);
        if (available_device_bytes() < decoder_shared_reserve)
            check(cudaErrorMemoryAllocation, "Reserve device headroom for batch decode");
    } catch (...) {
        for (int l = prepared_lanes; l < lanes; ++l)
            work[l].reset();
        throw;
    }
    allocations[prepared_lanes] = std::move(added);
    prepared_lanes = lanes;
}

void ConstraintWorkspace::allocate(Allocations& mem, bool wide) {
    if (ids == nullptr) {
        logits = mem.allocate<Bf16>(constraint_max_candidates);
        ids = mem.allocate<int>(constraint_max_candidates);
    }
    if (wide && (masked_logits == nullptr))
        masked_logits = mem.allocate<Bf16>(vocab_size);
    if (wide && (mask == nullptr))
        mask = mem.allocate<std::uint32_t>(constraint_mask_words);
}

std::size_t ConstraintWorkspace::bytes() const {
    return ((ids != nullptr) ? constraint_max_candidates * (sizeof(int) + sizeof(Bf16)) : 0) +
           ((mask != nullptr) ? constraint_mask_words * sizeof(std::uint32_t) : 0) +
           ((masked_logits != nullptr) ? vocab_size * sizeof(Bf16) : 0);
}

void select_constrained(LogitSelection work, const ConstraintWorkspace& sc,
                        ConstraintCandidates allowed, const SamplingParameters* samp, int pos,
                        void* samp_ws, cudaStream_t stream) {
    if (allowed.count == 0)
        throw std::logic_error("Output constraint has no remaining continuation");
    const bool wide = allowed.mask != nullptr;
    const int n = wide ? vocab_size : allowed.count;
    const auto* lg = wide ? sc.masked_logits : sc.logits;
    if (wide) {
        copy_cuda_async(sc.mask, allowed.mask, constraint_mask_words * sizeof(std::uint32_t),
                        cudaMemcpyHostToDevice, stream, "Upload allowed token mask");
        check(mask_constrained_logits(work.logits, sc.mask, sc.masked_logits, n, stream),
              "Mask disallowed logits");
    } else {
        copy_cuda_async(sc.ids, allowed.ids, n * sizeof(int), cudaMemcpyHostToDevice, stream,
                        "Upload allowed token IDs");
        check(gather_constrained_logits(work.logits, sc.ids, sc.logits, n, stream),
              "Gather allowed logits");
    }
    if (samp != nullptr) {
        auto p = *samp;
        p.top_k = std::min(p.top_k, allowed.count);
        check(sample_logits(lg, n, &work.argmax->token_id, p, pos, samp_ws, stream),
              "Sample allowed logits");
    } else {
        check(text_argmax(lg, n, work.argmax_scratch, work.argmax, stream),
              "Choose highest allowed logit");
    }
    check(remap_constrained_token(lg, wide ? nullptr : sc.ids, n, &work.argmax->token_id, stream),
          "Resolve allowed token ID");
}

void select_constrained(const Workspace& w, const ConstraintWorkspace& sc,
                        const ConstraintCursor& cur, const SamplingParameters* samp, int pos,
                        void* samp_ws, cudaStream_t stream) {
    select_constrained({w.logits, w.argmax_scratch, w.argmax}, sc,
                       {
                           static_cast<int>(cur.ids().size()),
                           cur.ids().data(),
                           cur.mask().empty() ? nullptr : cur.mask().data(),
                       },
                       samp, pos, samp_ws, stream);
}

Request::Request(int dev, RequestBlockCache* cache)
    : memory(dev, cache), work(memory), pages{}, states{} {
}

void Request::initialize(int cap, cudaStream_t stream, RequestKvStorage st) {
    cached_gqa_tokens = 0;
    kv_limit = st.limit;
    cache_kv_heads = st.heads;
    const bool loc = st.heads != mxfp8_kv_heads;
    gdn_history_stride = loc ? gdn_local_history_elements : gdn_history_elements;
    gdn_state_stride = loc ? gdn_local_state_elements : gdn_state_elements;
    const int pc = pages_for(cap);
    const int tpages = std::max(pc, pages_for(kv_limit));
    auto* table = memory.allocate<std::int32_t>(tpages);
    auto& lp = memory.transfers().logical_pages;
    lp.resize(tpages);
    if (st.slab != nullptr) {
        shared_prefix_pages = std::move(st.pages);
        for (int p = 0; p < pc; ++p)
            lp[p] = *shared_prefix_pages.at(p);
        if ((st.reuse != nullptr) && st.reuse->gqa_private_from % mxfp8_page_size != 0) {
            const int tail = st.reuse->gqa_private_from / mxfp8_page_size;
            st.slab->copy_tail(
                st.rank,
                {lp[tail], *st.reuse->gqa.at(tail), st.reuse->gqa_private_from % mxfp8_page_size},
                stream);
        }
        for (int l = 0; l < full_attention_layers; ++l)
            caches[l] = st.slab->cache({st.rank, l});
    } else {
        std::iota(lp.begin(), lp.end(), 0);
        caches = allocate_kv(memory, pc, cache_kv_heads);
    }
    copy_cuda_async(table, lp.data(), tpages * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream,
                    "Upload MXFP8 page table");
    pages = {table, pc};
    auto* gh = memory.allocate<Bf16>(gdn_layers * gdn_history_stride);
    auto* gr = memory.allocate<float>(gdn_layers * gdn_state_stride);
    for (int i = 0; i < gdn_layers; ++i)
        states[i] = {gh + (i * gdn_history_stride), gr + (i * gdn_state_stride)};
    if (loc)
        ReplayStorage<GdnLocal>::allocate(*this);
    else
        ReplayStorage<GdnFull>::allocate(*this);
    zero(gdn_replay.front().cursor, gdn_layers, stream);
}

void Request::grow_kv(int pos, int written, cudaStream_t stream) {
    written = std::max(written, cached_gqa_tokens);
    const int need = pages_for(pos);
    const int prev = pages.page_count;
    if (need <= prev)
        return;
    if (pos > kv_limit || written > prev * mxfp8_page_size)
        throw std::logic_error("Invalid decoder KV cache growth");
    const int next = std::min(pages_for(kv_limit), std::max(need, 2 * prev));
    const auto rep = allocate_kv(memory, next, cache_kv_heads);
    if (written != 0) {
        const auto pb = pages_for(written) * gqa_payload_bytes_per_page(cache_kv_heads);
        const auto sb = pages_for(written) * gqa_scale_bytes_per_page(cache_kv_heads);
        for (int l = 0; l < full_attention_layers; ++l) {
            const auto& o = caches[l];
            const auto& n = rep[l];
            const auto cp = [&](std::uint8_t* d, const std::uint8_t* s, std::size_t b) {
                copy_cuda_async(d, s, b, cudaMemcpyDeviceToDevice, stream, "Copy MXFP8 cache");
            };
            cp(n.key_payload, o.key_payload, pb);
            cp(n.value_payload, o.value_payload, pb);
            cp(n.key_scales, o.key_scales, sb);
            cp(n.value_scales, o.value_scales, sb);
        }
    }
    synchronize_cuda(stream, "Complete MXFP8 cache growth");
    memory.discard_graph();
    memory.free_block(caches.front().key_payload, kv_bytes(prev, cache_kv_heads));
    caches = rep;
    pages.page_count = next;
}

void Request::reset(cudaStream_t stream) {
    zero(states.front().history, gdn_layers * gdn_history_stride, stream);
    zero(states.front().recurrent, gdn_layers * gdn_state_stride, stream);
    zero(gdn_replay.front().cursor, gdn_layers, stream);
}

void restore_prefill_snapshot(Request& req, const PrefixPrefillSnapshot& snap,
                              cudaStream_t stream) {
    snap.restore(
        {
            req.states.front().history,
            req.states.front().recurrent,
            req.work.hidden,
            req.work.residual,
        },
        stream);
}

namespace {

bool peer_setup(cudaError_t status, const char* op) {
    if (status == cudaSuccess)
        return true;
    const auto recorded = cudaGetLastError();
    if (recorded != status && !CudaError::terminal(status))
        check(recorded, op);
    const bool unavail = status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported ||
                         status == cudaErrorInvalidValue;
    if (!unavail)
        check(status, op);
    return false;
}

cudaError_t peer_status(cudaError_t status) {
    const auto recorded = cudaGetLastError();
    return !CudaError::terminal(status) && CudaError::terminal(recorded) ? recorded : status;
}

void check_peer_sub(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        check(peer_status(status), op);
}

bool fast_prefill_peer(int device, int remote) {
    int major = 0;
    int minor = 0;
    int access = 0;
    int perf = 0;
    int atomics = 0;
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "Peer arch");
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "Peer arch");
    if (major != 10 || minor != 0)
        return false;
    check(cudaDeviceGetP2PAttribute(&access, cudaDevP2PAttrAccessSupported, device, remote),
          "Peer access");
    if (access == 0)
        return false;
    check(cudaDeviceGetP2PAttribute(&perf, cudaDevP2PAttrPerformanceRank, device, remote),
          "Peer perf");
    check(cudaDeviceGetP2PAttribute(&atomics, cudaDevP2PAttrNativeAtomicSupported, device, remote),
          "Peer atomics");
    return perf == 0 && atomics != 0;
}
}

void reclaim_prefill_workspaces(int device) {
    DeviceArena::current(device)->reclaim();
}

PrefillWorkspace::PrefillWorkspace(cudaStream_t stream, int capacity, GqaGeometry staged_geometry,
                                   PrefillStagingPlan plan)
    : stream(stream), capacity(capacity) {
    const int kvh = staged_geometry.kv_heads;
    if ((stream == nullptr) || capacity < 1 || capacity > grouped_prefill_max_rows ||
        (kvh != gqa_rank_geometry.kv_heads && kvh != gqa_full_geometry.kv_heads)) {
        throw std::invalid_argument("Invalid decoder prefill workspace");
    }
    if (capacity == 1)
        return;
    check(cudaGetLastError(), "Check CUDA state before prefill workspace");
    int device = 0;
    check(cudaStreamGetDevice(stream, &device), "Get prefill workspace device");
    arena_ = DeviceArena::current(device);
    constexpr std::size_t align = 128;
    constexpr std::size_t bpp =
        static_cast<std::size_t>(mxfp8_page_size) * mxfp8_head_dim * sizeof(__nv_bfloat16);
    static_assert(bpp % align == 0);
    const auto base = prefill_workspace_bytes(capacity);
    const auto offset = (base + align - 1) / align * align;
    const auto page_heads = [kvh](int extent) {
        const auto vis = std::clamp(extent, 0, text_attention_max_tokens);
        return static_cast<std::size_t>((vis + mxfp8_page_size - 1) / mxfp8_page_size) * kvh;
    };
    const auto alloc = [&](std::size_t ph, bool res) {
        const auto plane = ph * bpp;
        const auto vals = plane + (ph * sizeof(int));
        const auto total = plane != 0 ? offset + plane + vals : base;
        try {
            data = arena_->allocate(total);
        } catch (const CudaError& e) {
            if (e.status != cudaErrorMemoryAllocation)
                throw;
            return false;
        }
        bytes = total;
        if (plane != 0) {
            auto* keys = static_cast<std::byte*>(data) + offset;
            staging = {keys, plane, keys + plane, vals};
            resident_staging = res;
        }
        return true;
    };
    const auto pref = page_heads(plan.preferred.visible);
    const auto tail = page_heads(plan.ranked_tail_visible);
    if (tail > pref && alloc(tail, true))
        return;
    if (alloc(pref, plan.preferred.resident || (tail != 0 && tail <= pref)) || pref == 0)
        return;
    const auto fb = page_heads(plan.fallback.visible);
    if (fb != 0 && fb < pref && alloc(fb, plan.fallback.resident))
        return;
    alloc(0, false);
}

bool PrefillWorkspace::allow_peer_access(int peer_device) {
    return arena_ && arena_->allows_peer_access(peer_device);
}

PrefillWorkspace::~PrefillWorkspace() {
    if (release_status_ == cudaSuccess) {
        if (const auto status = release(); status != cudaSuccess) {
            static_cast<void>(std::fputs(
                (std::string("Release prefill workspace: ") + cudaGetErrorString(status) + "\n")
                    .c_str(),
                stderr));
        }
    }
}

cudaError_t PrefillWorkspace::release() noexcept {
    if (data != nullptr && release_status_ == cudaSuccess) {
        release_status_ = arena_->release_after(data, stream);
        data = nullptr;
        staging = {};
    }
    stream = nullptr;
    return release_status_;
}

void PrefillWorkspace::close() {
    check(release(), "Release prefill workspace");
}

PrefillPeerNorm::PrefillPeerNorm() noexcept = default;

PrefillPeerNorm::~PrefillPeerNorm() {
    for (const auto& r : ranks_) {
        if (r.produced != nullptr)
            (void)cudaEventDestroy(r.produced);
        if (r.consumed != nullptr)
            (void)cudaEventDestroy(r.consumed);
    }
}

void PrefillPeerNorm::prepare(PrefillWorkspace& root, PrefillWorkspace& peer, int root_dev,
                              int peer_dev) {
    if (root_dev == peer_dev || !fast_prefill_peer(root_dev, peer_dev) ||
        !fast_prefill_peer(peer_dev, root_dev))
        return;
    ranks_ = {{{root_dev, root.stream}, {peer_dev, peer.stream}}};
    for (const auto& r : ranks_) {
        cudaStreamCaptureStatus cap{};
        check(cudaStreamIsCapturing(r.stream, &cap), "Check prefill peer stream capture");
        if (cap != cudaStreamCaptureStatusNone)
            return;
    }
    if (!root.allow_peer_access(peer_dev))
        return;
    {
        const DeviceScope scope(peer_dev);
        if (!peer.allow_peer_access(root_dev))
            return;
    }
    for (auto& r : ranks_) {
        const DeviceScope scope(r.device);
        if (!peer_setup(cudaEventCreateWithFlags(&r.produced, cudaEventDisableTiming), "Peer ev") ||
            !peer_setup(cudaEventCreateWithFlags(&r.consumed, cudaEventDisableTiming), "Peer ev"))
            return;
    }
    ready_ = true;
}

bool PrefillPeerNorm::enqueue(const std::array<PrefillPeerNormRow, 2>& norms, int rows, bool vec,
                              bool full_causal, bool full_group) const {
    if (!ready_ || rows <= 0 || rows > grouped_prefill_max_rows ||
        !aligned_prefill_peer_norm(norms[0]) || !aligned_prefill_peer_norm(norms[1]))
        return false;
    try {
        for (const auto& r : ranks_) {
            const DeviceScope scope(r.device);
            check_peer_sub(cudaEventRecord(r.produced, r.stream), "Publish prefill projection");
        }
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& r = ranks_[i];
            const DeviceScope scope(r.device);
            check_peer_sub(cudaStreamWaitEvent(r.stream, ranks_[1 - i].produced, 0), "Wait peer");
            const auto* src = norms[1 - i].branch;
            const auto st = full_causal
                                ? prefill_peer_rms_quantize(norms[i], src, r.stream)
                                : prefill_peer_rms_quantize_rows(norms[i], src, static_cast<int>(i),
                                                                 rows, vec, full_group, r.stream);
            check(st, "Reduce, normalize and quantize paired prefill");
            check_peer_sub(cudaEventRecord(r.consumed, r.stream), "Publish peer read end");
        }
        for (std::size_t i = 0; i < 2; ++i) {
            check_peer_sub(cudaStreamWaitEvent(ranks_[i].stream, ranks_[1 - i].consumed, 0),
                           "Fence peer prefill");
        }
    } catch (...) {
        cudaError_t term = cudaSuccess;
        for (const auto& r : ranks_) {
            const auto st = peer_status(cudaStreamSynchronize(r.stream));
            if (term == cudaSuccess && CudaError::terminal(st))
                term = st;
        }
        check(term, "Drain grouped prefill after failed peer submission");
        throw;
    }
    return true;
}
}
