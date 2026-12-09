#include "sglang/decoder_verify.h"

#include "sglang/parallel/client.h"

#include <exception>
#include <iostream>
#include <new>

namespace sglang::decoder {

template <>
tp_verify_graph::DeviceBinding*
Allocations::allocate<tp_verify_graph::DeviceBinding>(std::size_t count) {
    return static_cast<tp_verify_graph::DeviceBinding*>(
        allocate_elements(count, sizeof(tp_verify_graph::DeviceBinding)));
}
}

namespace sglang::decoder::tp_verify_graph {

int packet_rows(const VerificationRow* rows, int remaining) {
    constexpr int lanes = decoder_batch_max_mtp_lanes;
    const int packet = rows[0].binding_lane / lanes;
    const int limit = std::min(remaining, verification_packet_rows);
    int count = 1;
    while (count < limit && rows[count].binding_lane / lanes == packet)
        ++count;
    return count;
}

bool SplitGroup::operator==(const SplitGroup& o) const {
    return first == o.first && count == o.count && variant == o.variant;
}

cudaError_t read(const GqaBinding* live, const std::array<int, max_rows>& indices, int rows,
                 int query_heads, cudaStream_t stream) {
    return decoder::read_short_gqa_graph(live->reads, indices.data(), rows, query_heads, stream);
}

cudaError_t exchange_rows(const DeviceBinding* table, int rows, bool output, cudaStream_t stream) {
    const auto& api = cuda_execution_api(current_cuda_execution());
    const auto* src = output ? table->resident : table->request;
    const auto* dst = output ? table->request : table->resident;
    return static_cast<cudaError_t>(api.rows->copy_paired_device(
        src, dst, rows, hidden_size * sizeof(Bf16), static_cast<int32_t>(output), stream));
}

namespace {

constexpr int graph_slots = 32;
constexpr int collectives_per_forward = 2 * layer_count;

std::array<HostBinding*, 2>& active_bindings() {
    thread_local std::array<HostBinding*, 2> active{};
    return active;
}

bool capture_rejected(cudaError_t s) {
    return s == cudaErrorNotSupported || s == cudaErrorMemoryAllocation ||
           s == cudaErrorStreamCaptureUnsupported || s == cudaErrorStreamCaptureInvalidated ||
           s == cudaErrorStreamCaptureUnjoined;
}

void warn_cuda(cudaError_t s, const char* op) noexcept {
    if (s != cudaSuccess)
        std::cerr << "sglang decoder: " << op << ": " << cudaGetErrorString(s) << '\n';
}

bool streams_available(const std::array<int, 2>& devs, const std::array<cudaStream_t, 2>& streams) {
    for (int r = 0; r < 2; ++r) {
        const DeviceScope scope(devs[r]);
        auto st = cudaStreamCaptureStatusNone;
        check(cudaStreamIsCapturing(streams[r], &st), "Check TP verifier stream capture");
        if (st != cudaStreamCaptureStatusNone)
            return false;
    }
    return true;
}

struct LaneLayout {
    std::array<int, target_verify_max_rows> rows{};
    int depth = 0, long_start = 0;
    bool operator==(const LaneLayout&) const = default;
};

using Input = std::array<const VerificationRow*, 2>;
using DecodeInput = std::array<const ForwardLane*, 2>;

struct Layout {
    std::array<LaneLayout, max_lanes> lanes{};
    std::array<int, max_rows> short_rows{}, split_rows{}, short_split_rows{};
    int row_count = 0, lane_count = 0, max_depth = 0;
    int short_count = 0, split_count = 0, long_count = 0, short_split_count = 0;
    bool singleton_fused = false, ordinary = false, packed_act = false;
    std::array<SplitGroup, max_rows / verification_packet_rows> splits{};
    int split_groups = 0;
    gqa_decode::LongDecodeShape long_shape{};
    std::uint32_t decode_split = 0;
    bool operator==(const Layout&) const = default;
};

bool valid_caches(const Request& req, int need) {
    return std::ranges::all_of(req.caches, [&](const auto& c) {
        return c.kv_heads == gqa_rank_geometry.kv_heads && cache_covers(c, req.pages, need);
    });
}

int seed_depth(const VerificationRow* pkt, const VerificationRow& s, cudaStream_t stream,
               const Layout& lay, int lane) {
    if (!s.first || (s.request == nullptr) || (s.verification == nullptr) || s.position < 0 ||
        !s.verification->rank_local_gdn || s.verification->stream != stream)
        return 0;
    const int d = s.verification->pending_rows;
    if (d < 1 || d > target_verify_max_rows || s.position > text_attention_max_tokens - d ||
        !valid_caches(*s.request, s.position + d))
        return 0;
    for (int p = 0; p < lane; ++p) {
        const auto& e = pkt[lay.lanes[p].rows[0]];
        if (s.request->pages.device_pages == e.request->pages.device_pages ||
            s.verification == e.verification)
            return 0;
    }
    return d;
}

bool match_lane_row(const VerificationRow& seed, const VerificationRow& r, int d) {
    return (r.binding == nullptr) && !r.constrained && (r.work != nullptr) && r.first == (d == 0) &&
           r.verification == seed.verification && r.request == seed.request &&
           r.position == seed.position + d;
}

bool plan_lanes(const VerificationRow* pkt, cudaStream_t stream, Layout& lay) {
    int first = 0;
    for (int lane = 0; lane < lay.lane_count;) {
        const int w = std::min(decoder_batch_max_mtp_lanes, lay.lane_count - lane);
        int longest = 0;
        for (int o = 0; o < w; ++o) {
            if (first + o >= lay.row_count)
                return false;
            const int d = seed_depth(pkt, pkt[first + o], stream, lay, lane + o);
            if (d == 0)
                return false;
            lay.lanes[lane + o] = {.rows = {first + o}, .depth = d};
            longest = std::max(longest, d);
        }
        lay.max_depth = std::max(lay.max_depth, longest);
        for (int d = 0; d < longest; ++d) {
            for (int o = 0; o < w; ++o) {
                auto& e = lay.lanes[lane + o];
                if (d >= e.depth)
                    continue;
                if (first == lay.row_count || !match_lane_row(pkt[e.rows[0]], pkt[first], d))
                    return false;
                e.rows[d] = first++;
            }
        }
        lane += w;
    }
    return first == lay.row_count;
}

void plan_attention(Layout& lay, const VerificationRow* pkt, bool packed) {
    gqa_decode::LongBatch lb;
    GqaVerifySelection sel{};
    lay.long_count = plan_gqa_verify_long(pkt, {lay.row_count, 0}, lb, sel);
    if (lay.long_count != 0)
        lay.long_shape = gqa_decode::long_decode_shape(lb, lay.long_count);
    for (int l = 0; l < lay.lane_count; ++l)
        for (auto& e = lay.lanes[l];
             e.long_start < e.depth && ((lay.long_count == 0) || !sel[e.rows[e.long_start]]);)
            ++e.long_start;
    for (int first = 0; first < lay.row_count;) {
        const int w = packed ? packet_rows(pkt + first, lay.row_count - first) : lay.row_count;
        std::array<PagedDecodeLane, verification_packet_rows> reads;
        const int start = lay.split_count;
        for (int i = first; i < first + w; ++i) {
            if ((lay.long_count != 0) && sel[i])
                continue;
            const auto& r = pkt[i];
            if (short_split_verify_position(r)) {
                lay.short_split_rows[lay.short_split_count++] = i;
            } else if (r.position < target_split_first_position) {
                lay.short_rows[lay.short_count++] = i;
            } else {
                reads[lay.split_count - start] = {
                    r.request->caches[0],
                    r.request->pages,
                    r.position,
                    paged_gqa_buffers(*r.work),
                };
                lay.split_rows[lay.split_count++] = i;
            }
        }
        if (const int cnt = lay.split_count - start; cnt != 0)
            lay.splits[lay.split_groups++] = {
                start,
                cnt,
                gqa_decode::split_variant(reads.data(), cnt, text_attention_max_tokens),
            };
        first += w;
    }
}

std::optional<Layout> plan(const Input& in, int lanes, int rows,
                           const std::array<cudaStream_t, 2>& streams, bool singleton_fused,
                           bool packed) {
    if (lanes < 1 || lanes > max_lanes || rows < lanes || rows > max_rows ||
        (!packed && lanes > decoder_batch_max_mtp_lanes))
        return std::nullopt;
    Layout lay{};
    Layout peer{};
    lay.lane_count = peer.lane_count = lanes;
    lay.row_count = peer.row_count = rows;
    lay.singleton_fused = peer.singleton_fused = singleton_fused;
    lay.packed_act = peer.packed_act = packed;
    if (!plan_lanes(in[0], streams[0], lay) || !plan_lanes(in[1], streams[1], peer))
        return std::nullopt;
    for (int r = 0; r < rows; ++r)
        if (in[0][r].position != in[1][r].position)
            return std::nullopt;
    plan_attention(lay, in[0], packed);
    plan_attention(peer, in[1], packed);
    return lay == peer ? std::optional(lay) : std::nullopt;
}

std::optional<Layout> plan_decode(const DecodeInput& in, int count) {
    static_assert(decoder_batch_max_lanes <= 32 && decoder_batch_max_lanes <= max_rows);
    if (count < 1 || count > decoder_batch_max_lanes)
        return std::nullopt;
    Layout lay{};
    lay.ordinary = true;
    lay.row_count = lay.lane_count = count;
    for (int i = 0; i < count; ++i) {
        if (in[0][i].position != in[1][i].position || in[0][i].token_id != in[1][i].token_id)
            return std::nullopt;
        for (const auto* l : {&in[0][i], &in[1][i]})
            if ((l->request == nullptr) || l->mode != TextGdnMode::decode ||
                (l->feature != nullptr) || (l->mrope != nullptr) || l->token_id < 0 ||
                l->token_id >= vocab_size || l->position < 0 ||
                l->position >= text_attention_max_tokens ||
                !valid_caches(*l->request, l->position + 1))
                return std::nullopt;
        if (target_split_position(in[0][i].position, text_attention_max_tokens))
            lay.decode_split |= std::uint32_t{1} << static_cast<unsigned>(i);
    }
    return lay;
}

bool same_map(const Mxfp8KvCache& a, const Mxfp8KvCache& b) {
    return a.key_payload == b.key_payload && a.value_payload == b.value_payload &&
           a.key_scales == b.key_scales && a.value_scales == b.value_scales &&
           a.page_count == b.page_count && a.kv_heads == b.kv_heads;
}

struct Rank {
    static constexpr auto value_el = std::size_t{max_rows} * GdnLocal::value_width;
    static constexpr auto qkv_el = std::size_t{max_rows} * GdnLocal::qkv_width;
    static constexpr auto gate_el = std::size_t{max_rows} * GdnLocal::value_heads;

    Rank(int id, cudaStream_t s)
        : device(id), stream(s), memory(id), table(memory.allocate<DeviceBinding>(1)),
          attention(memory.allocate<Bf16>(value_el)), z(memory.allocate<Bf16>(value_el)),
          observed(memory.allocate<Bf16>(value_el)),
          packed(memory.allocate<Bf16>(2 * (qkv_el + gate_el))) {
        try {
            constexpr auto align = alignof(DeviceBinding);
            auto bytes = sizeof(DeviceBinding) + align - 1;
            check(cudaMallocHost(&host, bytes), "Allocate pinned TP verifier binding");
            auto* p = host;
            staging = new (std::align(align, sizeof(DeviceBinding), p, bytes)) DeviceBinding{};
            check(cudaEventCreateWithFlags(&edge, cudaEventDisableTiming),
                  "Create TP verifier edge");
        } catch (...) {
            if (host != nullptr)
                warn_cuda(cudaFreeHost(host), "Free failed TP verifier binding");
            throw;
        }
    }

    ~Rank() {
        if (edge != nullptr)
            warn_cuda(cudaEventDestroy(edge), "Destroy TP verifier edge");
        if (host != nullptr)
            warn_cuda(cudaFreeHost(host), "Free TP verifier binding");
    }

    void close() {
        const DeviceScope scope(device);
        if (edge != nullptr)
            check(cudaEventDestroy(std::exchange(edge, nullptr)), "Destroy TP verifier edge");
        if (host != nullptr)
            check(cudaFreeHost(std::exchange(host, nullptr)), "Free TP verifier binding");
        memory.close();
    }

    Rank(const Rank&) = delete;
    Rank& operator=(const Rank&) = delete;
    Rank(Rank&&) = delete;
    Rank& operator=(Rank&&) = delete;

    void allocate_rows(int rows) {
        for (; allocated < rows; ++allocated)
            work[allocated] = Workspace(memory, attention);
    }

    void bind_row(Workspace& w, std::size_t row, Bf16* gb, Bf16* ga) const {
        w.attention = attention + (row * GdnLocal::value_width);
        w.gdn_z = z + (row * GdnLocal::value_width);
        w.gdn_qkv = packed + (row * GdnLocal::qkv_width);
        w.gdn_b = gb + (row * GdnLocal::value_heads);
        w.gdn_a = ga + (row * GdnLocal::value_heads);
    }

    bool prepare(const VerificationRow* pkt, const Layout& lay, std::uint8_t* packed_act) {
        auto* conv = packed + qkv_el;
        auto* gb = conv + qkv_el;
        auto* ga = gb + gate_el;
        auto* fp8_base =
            packed_act != nullptr ? packed_act : reinterpret_cast<std::uint8_t*>(work[0].logits);
        std::size_t first = 0;
        for (int l = 0; l < lay.lane_count; ++l) {
            const auto& e = lay.lanes[l];
            const auto val = first * GdnLocal::value_width;
            const auto qkv = first * GdnLocal::qkv_width;
            const auto gt = first * GdnLocal::value_heads;
            gdn[l] = {
                {},
                {packed + qkv, conv + qkv, gb + gt, ga + gt},
                z + val,
                observed + val,
                attention + val,
                e.depth,
            };
            for (int d = 0; d < e.depth; ++d) {
                const int r = e.rows[d];
                bind_row(work[r], first + static_cast<std::size_t>(d), gb, ga);
                gdn[l].fp8[d] = {
                    fp8_base + (static_cast<std::ptrdiff_t>(r) * GdnLocal::value_width),
                    work[r].activation.scales,
                };
            }
            first += e.depth;
        }
        for (int i = 0; i < lay.row_count; ++i) {
            const auto& r = pkt[i];
            const auto& f = work[i];
            staging->request[i] = {r.work->hidden, r.work->residual};
            staging->resident[i] = {f.hidden, f.residual};
            staging->rotary[i] = r.rotary_position < 0 ? r.position : r.rotary_position;
            for (int layer = 0; layer < full_attention_layers; ++layer)
                staging->gqa[layer].reads[i] = {
                    r.request->caches[layer],
                    r.request->pages,
                    r.position,
                    paged_gqa_buffers(f),
                };
        }
        if ((lay.short_split_count != 0) &&
            !short_split_readable(*staging, lay.short_split_rows, lay.short_split_count))
            return false;
        for (int layer = 0; layer < gdn_layers; ++layer)
            for (int l = 0; l < lay.lane_count; ++l) {
                staging->gdn[layer][l] = gdn[l];
                staging->gdn[layer][l].state = pkt[lay.lanes[l].rows[0]].request->gdn_replay[layer];
            }
        if (lay.long_count != 0)
            for (auto& layer : staging->gqa)
                if (!prepare_long(layer, lay))
                    return false;
        return true;
    }

    bool prepare(const ForwardLane* pkt, const Layout& lay, const std::uint8_t* packed_act) {
        (void)packed_act;
        constexpr std::size_t stride = GdnLocal::qkv_width + GdnLocal::value_width;
        static_assert(decoder_batch_max_lanes * stride <= qkv_el);
        auto* scratch = packed + qkv_el;
        auto* gb = scratch + qkv_el;
        auto* ga = gb + gate_el;
        for (int i = 0; i < lay.row_count; ++i) {
            const auto& l = pkt[i];
            const auto& req = *l.request;
            auto& f = work[i];
            bind_row(f, static_cast<std::size_t>(i), gb, ga);
            f.gdn_scratch = scratch + (static_cast<std::size_t>(i) * stride);
            staging->tokens[i] = l.token_id;
            staging->request[i] = {req.work.hidden, req.work.residual};
            staging->resident[i] = {f.hidden, f.residual};
            const int rotary = l.rotary_position < 0 ? l.position : l.rotary_position;
            auto& d = staging->decode[i];
            d = {};
            d.position = l.position;
            d.rotary_position = rotary;
            d.scores = f.gqa_scores(req.pages.page_count * mxfp8_page_size);
            d.pages = req.pages;
            d.caches = req.caches;
            d.gdn_replay = req.gdn_replay;
        }
        return true;
    }

    static bool prepare_long(GqaBinding& layer, const Layout& lay) {
        int ll = 0;
        for (int l = 0; l < lay.lane_count; ++l) {
            const auto& e = lay.lanes[l];
            if (e.long_start == e.depth)
                continue;
            auto& b = layer.long_reads[ll++];
            auto& req = b.request;
            const auto& seed = layer.reads[e.rows[e.long_start]];
            const bool enc = !same_map(req.cache, seed.cache);
            req.pages = seed.pages;
            req.first = seed.position;
            req.count = e.depth - e.long_start;
            for (int d = 0; d < req.count; ++d)
                req.rows[d] = layer.reads[e.rows[e.long_start + d]].buffers;
            if (enc) {
                req.cache = seed.cache;
                const auto st = gqa_decode::prepare_long_decode_binding(b);
                if (!st || *st != cudaSuccess)
                    req.cache = {};
                if (!st)
                    return false;
                check(*st, "Encode TP verifier KV tensor maps");
            }
        }
        return true;
    }

    int device;
    cudaStream_t stream;
    Allocations memory;
    DeviceBinding* table;
    DeviceBinding* staging = nullptr;
    void* host = nullptr;
    cudaEvent_t edge = nullptr;
    Bf16 *attention, *z, *observed, *packed;
    int allocated = 0;
    Workspace work[max_rows];
    gdn_replay_ssm::Lane gdn[max_lanes];
};

void sync_edge(const Rank& src, const Rank& dst, const char* rec_op, const char* wait_op) {
    {
        const DeviceScope scope(src.device);
        check(cudaEventRecord(src.edge, src.stream), rec_op);
    }
    const DeviceScope scope(dst.device);
    check(cudaStreamWaitEvent(dst.stream, src.edge), wait_op);
}
}

class Graph {
  public:
    Graph(const std::array<int, 2>& devs, const std::array<cudaStream_t, 2>& streams)
        : execution(current_cuda_execution()), api(cuda_execution_api(execution)) {
        for (int r = 0; r < 2; ++r) {
            const DeviceScope scope(devs[r]);
            ranks[r] = std::make_unique<Rank>(devs[r], streams[r]);
        }
    }

    ~Graph() {
        if (!shutdown())
            for (auto& r : ranks)
                std::ignore = r.release();
    }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    Graph(Graph&&) = delete;
    Graph& operator=(Graph&&) = delete;

    bool matches(const std::array<int, 2>& devs, const std::array<cudaStream_t, 2>& streams) const {
        const auto cur = current_cuda_execution();
        return execution.api == cur.api && execution.context == cur.context &&
               ranks[0]->device == devs[0] && ranks[1]->device == devs[1] &&
               ranks[0]->stream == streams[0] && ranks[1]->stream == streams[1];
    }

    bool shutdown(bool fenced = false) noexcept {
        if (closed)
            return true;
        try {
            if (in_flight && !fenced) {
                for (const auto& r : ranks) {
                    const DeviceScope scope(r->device);
                    check(static_cast<cudaError_t>(
                              api.synchronize_stream(execution.context, r->stream)),
                          "Fence TP verifier replay");
                }
            }
            in_flight = false;
            const DeviceScope scope(ranks[0]->device);
            for (auto& e : entries)
                destroy(e);
            for (const auto& r : ranks)
                r->close();
            closed = true;
            return true;
        } catch (const CudaError& err) {
            warn_cuda(err.status, err.what());
            return false;
        }
    }

    template <typename Packet, typename Forward>
    int replay(const Packet& in, const Layout& lay, const Forward& fwd, bool& replicated,
               const std::array<std::uint8_t*, 2>& packed_act) {
        if (in_flight) {
            const DeviceScope scope(ranks[0]->device);
            const auto st = cudaEventQuery(ranks[0]->edge);
            if (st == cudaErrorNotReady)
                return -1;
            check(st, "Check previous TP graph replay");
            in_flight = false;
        }
        auto& e = entry_for(lay);
        if (e.rejected)
            return -1;
        try {
            for (int r = 0; r < 2; ++r) {
                const DeviceScope scope(ranks[r]->device);
                ranks[r]->allocate_rows(lay.row_count);
                if (!ranks[r]->prepare(in[r], lay, packed_act[r]))
                    return -1;
            }
            if (!e.executable && !capture(e, in, lay, fwd)) {
                reject(e, "incomplete capture");
                return -1;
            }
        } catch (const CudaError& err) {
            if (e.source || e.executable || !capture_rejected(err.status))
                throw;
            const auto pending = cudaGetLastError();
            if (pending != err.status && !capture_rejected(pending))
                check(pending, "Check CUDA status before eager TP verification");
            reject(e, err.what());
            return -1;
        }
        submit(e.executable, lay);
        replicated = e.replicated;
        return e.two_shot;
    }

    void complete() noexcept {
        in_flight = false;
    }
    bool pending() const noexcept {
        return in_flight;
    }

  private:
    struct Entry {
        Layout layout{};
        SglangCudaGraphExecV1* executable = nullptr;
        SglangCudaGraphV1* source = nullptr;
        std::uint64_t used = 0;
        bool rejected = false, replicated = false;
        int two_shot = 0;
    };

    static void reject(Entry& e, const char* reason) {
        e.rejected = true;
        std::cerr << "sglang decoder: TP verifier graph lanes=" << e.layout.lane_count
                  << " rows=" << e.layout.row_count << " declined: " << reason << '\n';
    }

    void destroy_source(Entry& e) const {
        if (e.source != nullptr)
            check(static_cast<cudaError_t>(
                      api.destroy_graph(execution.context, std::exchange(e.source, nullptr))),
                  "Destroy TP verifier source graph");
    }

    void destroy(Entry& e) const {
        if (e.executable != nullptr)
            check(static_cast<cudaError_t>(api.destroy_graph_exec(
                      execution.context, std::exchange(e.executable, nullptr))),
                  "Destroy TP verifier executable");
        destroy_source(e);
    }

    Entry& entry_for(const Layout& lay) {
        auto* rep = entries.begin();
        for (auto* it = entries.begin(); it != entries.end(); ++it) {
            if (it->used != 0 && it->layout == lay) {
                it->used = ++clock;
                return *it;
            }
            if (it->used < rep->used)
                rep = it;
        }
        const DeviceScope scope(ranks[0]->device);
        destroy(*rep);
        *rep = {.layout = lay, .used = ++clock};
        return *rep;
    }

    static HostBinding make_binding(const Rank& r, const Layout& l) {
        HostBinding b{
            r.stream,     r.table,       l.row_count,    l.lane_count, l.max_depth,
            l.short_rows, l.short_count, l.split_rows,   l.splits,     l.split_groups,
            l.long_count, l.long_shape,  l.decode_split,
        };
        b.short_split_rows = l.short_split_rows;
        b.short_split_count = l.short_split_count;
        return b;
    }

    static void copy_rows(const Rank& r, int rows, bool out) {
        const DeviceScope scope(r.device);
        check(exchange_rows(r.table, rows, out, r.stream), "Capture TP verifier row copy");
    }

    template <typename Forward>
    bool enqueue_capture(const Input& in, const Layout& lay, const Forward& fwd) {
        std::array<std::array<VerificationRow, max_rows>, 2> res;
        for (int r = 0; r < 2; ++r) {
            for (int i = 0; i < lay.row_count; ++i) {
                res[r][i] = in[r][i];
                res[r][i].work = &ranks[r]->work[i];
            }
            copy_rows(*ranks[r], lay.row_count, false);
        }
        const bool rep = fwd(Input{res[0].data(), res[1].data()});
        for (const auto& r : ranks)
            copy_rows(*r, lay.row_count, true);
        return rep;
    }

    template <typename Forward>
    bool enqueue_capture([[maybe_unused]] const DecodeInput& input, const Layout& lay,
                         const Forward& fwd) {
        std::array<std::array<BatchGraphLane, decoder_batch_max_lanes>, 2> res;
        for (int r = 0; r < 2; ++r)
            for (int i = 0; i < lay.row_count; ++i)
                res[r][i] = {&ranks[r]->work[i], &ranks[r]->table->decode[i]};
        const bool rep = fwd(res[0].data(), res[1].data());
        for (const auto& r : ranks)
            copy_rows(*r, lay.row_count, true);
        return rep;
    }

    template <typename Packet, typename Forward>
    bool capture(Entry& e, const Packet& in, const Layout& lay, const Forward& fwd) {
        const auto& root = *ranks[0];
        const auto& peer = *ranks[1];
        const DeviceScope root_scope(root.device);
        check(cudaGetLastError(), "Check CUDA status before TP verifier capture");
        check(static_cast<cudaError_t>(api.begin_capture(execution.context, root.stream)),
              "Begin TP verifier capture");
        HostBinding bindings[]{make_binding(root, lay), make_binding(peer, lay)};
        bool joined = false;
        std::exception_ptr err;
        try {
            sync_edge(root, peer, "Fork TP verifier capture", "Join TP verifier capture");
            joined = true;
            active_bindings() = {&bindings[0], &bindings[1]};
            e.replicated = enqueue_capture(in, lay, fwd);
        } catch (...) {
            err = std::current_exception();
        }
        active_bindings() = {};
        if (joined) {
            try {
                sync_edge(peer, root, "Record TP verifier capture tail",
                          "Merge TP verifier capture");
            } catch (...) {
                if (!err)
                    err = std::current_exception();
            }
        }
        const auto ended =
            static_cast<cudaError_t>(api.end_capture(execution.context, root.stream, &e.source));
        if (!streams_available({root.device, peer.device}, {root.stream, peer.stream})) {
            destroy_source(e);
            throw std::runtime_error("TP verifier stream remains in capture");
        }
        const bool complete =
            std::all_of(std::begin(bindings), std::end(bindings), [](const HostBinding& b) {
                return b.gqa_calls == full_attention_layers && b.gdn_calls == gdn_layers &&
                       b.collectives == collectives_per_forward;
            });
        if (ended != cudaSuccess || err || !complete) {
            destroy_source(e);
            if (CudaError::terminal(ended))
                check(ended, "End TP verifier capture");
            if (err)
                std::rethrow_exception(err);
            check(ended, "End TP verifier capture");
            return false;
        }
        const auto inst = static_cast<cudaError_t>(
            api.instantiate_graph(execution.context, e.source, &e.executable));
        destroy_source(e);
        if (inst == cudaErrorInvalidValue) {
            if (const auto pending = cudaGetLastError(); pending != inst)
                check(pending, "Check rejected TP verifier executable");
            return false;
        }
        e.two_shot = bindings[0].two_shot;
        check(inst, "Instantiate TP verifier graph");
        return true;
    }

    void submit(SglangCudaGraphExecV1* exec, const Layout& lay) {
        const auto& root = *ranks[0];
        const auto& peer = *ranks[1];
        const std::size_t bytes = lay.ordinary ? offsetof(DeviceBinding, decode) +
                                                     (lay.row_count * sizeof(BatchDecodeBinding))
                                               : sizeof(DeviceBinding);
        in_flight = true;
        for (auto& r : ranks) {
            const DeviceScope scope(r->device);
            check(cudaMemcpyAsync(r->table, r->staging, bytes, cudaMemcpyHostToDevice, r->stream),
                  "Upload TP verifier binding");
        }
        sync_edge(peer, root, "Publish peer TP verifier inputs",
                  "Wait for peer TP verifier inputs");
        {
            const DeviceScope scope(root.device);
            check(static_cast<cudaError_t>(api.launch_graph(execution.context, exec, root.stream)),
                  "Replay TP verifier graph");
        }
        sync_edge(root, peer, "Publish TP verifier completion",
                  "Order peer TP verifier completion");
    }

    const SglangCapabilityV1 execution;
    const SglangCudaExecutionV1& api;
    std::array<std::unique_ptr<Rank>, 2> ranks{};
    std::array<Entry, graph_slots> entries{};
    std::uint64_t clock = 0;
    bool in_flight = false, closed = false;
};

namespace {

template <typename Packet, typename Forward>
bool try_replay_graph(std::shared_ptr<Graph>& owner, bool& disabled, cudaStream_t& cap_stream,
                      const Packet& in, const std::optional<Layout>& lay,
                      const std::array<int, 2>& devs, const std::array<cudaStream_t, 2>& streams,
                      TensorParallel& group, const Forward& fwd, bool& replicated,
                      const std::array<std::uint8_t*, 2>& packed_act) {
    if (!lay)
        return false;
    cap_stream = streams[0];
    const auto count = static_cast<std::size_t>(lay->row_count) * hidden_size;
    if (disabled || !group.fused_graph_eligible() ||
        (!group.supports_mnnvl_oneshot(count) && !group.supports_mnnvl_twoshot(count)) ||
        !streams_available(devs, streams))
        return false;
    if (!owner) {
        check(cudaGetLastError(), "Check CUDA status before TP verifier allocation");
        try {
            owner = std::make_shared<Graph>(devs, streams);
        } catch (const CudaError& err) {
            if (!capture_rejected(err.status))
                throw;
            if (const auto pending = cudaGetLastError();
                pending != err.status && !capture_rejected(pending))
                check(pending, "Check CUDA status after TP verifier allocation");
            disabled = true;
            warn_cuda(err.status, "Disable TP verifier graph scratch allocation");
            return false;
        }
    }
    if (!owner->matches(devs, streams))
        return false;
    try {
        const int two_shot = owner->replay(in, *lay, fwd, replicated, packed_act);
        if (two_shot < 0)
            return false;
        group.record_fused_graph_replay(lay->row_count, collectives_per_forward, two_shot);
    } catch (...) {
        if (owner->pending())
            group.fail_fused_graph_replay();
        throw;
    }
    return true;
}
}

Submission::Submission(TensorParallel& transport, Graph* graph) noexcept
    : group(transport), owner(graph), uncaught(std::uncaught_exceptions()) {
}

Submission::~Submission() {
    if (owner == nullptr)
        return;
    if (std::uncaught_exceptions() != uncaught)
        group.fail_fused_graph_replay();
    else
        owner->complete();
}

bool close(std::shared_ptr<Graph>& owner, TensorParallel& group, bool fenced) noexcept {
    if (auto* g = owner.get(); (g != nullptr) && !g->shutdown(fenced)) {
        group.fail_fused_graph_replay();
        return false;
    }
    owner.reset();
    return true;
}

bool owns_collective(const cudaStream_t streams[], int rows) {
    const auto& a = active_bindings();
    return (a[0] != nullptr) && (a[1] != nullptr) && a[0]->stream == streams[0] &&
           a[1]->stream == streams[1] && a[0]->rows == rows && a[1]->rows == rows;
}

void record_collective(cudaStream_t stream, bool two_shot) {
    const auto& a = active_bindings();
    if ((a[0] != nullptr) && (a[1] != nullptr) && a[0]->stream == stream)
        for (auto* r : a) {
            ++r->collectives;
            r->two_shot += static_cast<int>(two_shot);
        }
}

HostBinding* binding(cudaStream_t stream) {
    for (auto* r : active_bindings())
        if ((r != nullptr) && r->stream == stream)
            return r;
    return nullptr;
}
}

namespace sglang {
using namespace decoder;

tp_verify_graph::Graph* Decoder::Model::forward_verification_tp(
    const Model& peer, const VerificationRow* rows, const VerificationRow* peer_rows, int count,
    int total, cudaStream_t stream, cudaStream_t peer_stream, TensorParallel& group,
    const TpPartials& primary_partials, const TpPartials& peer_partials,
    std::uint8_t* primary_packed, std::uint8_t* peer_packed, bool greedy, bool capture,
    bool& eager_replicated) const {
    const tp_verify_graph::Input input{rows, peer_rows};
    const auto fwd = [&](const tp_verify_graph::Input& live) {
        return forward_layers_tp(peer, live[0], live[1], total, stream, group, peer_stream,
                                 primary_partials, peer_partials, primary_packed, peer_packed,
                                 count == 1 && greedy);
    };
    if (capture && (tp != nullptr) &&
        ((tp->verification_capture_stream == nullptr) ||
         tp->verification_capture_stream == stream)) {
        const auto lay =
            tp_verify_graph::plan(input, count, total, {stream, peer_stream},
                                  count == 1 && greedy && total >= 3 && total <= fused_verify_rows,
                                  (primary_packed != nullptr) && (peer_packed != nullptr));
        if (tp_verify_graph::try_replay_graph(
                tp->verification_capture, tp->verification_capture_disabled,
                tp->verification_capture_stream, input, lay, {device, peer.device},
                {stream, peer_stream}, group, fwd, eager_replicated, {primary_packed, peer_packed}))
            return tp->verification_capture.get();
    }
    eager_replicated = fwd(input);
    return nullptr;
}

bool Decoder::Model::forward_tp(const Model& peer, const ForwardLane* primary_lanes,
                                const ForwardLane* peer_lanes, int count, cudaStream_t stream,
                                cudaStream_t peer_stream, TensorParallel& group,
                                const TpPartials& primary_partials, const TpPartials& peer_partials,
                                bool capture) const {
    if ((primary_lanes == nullptr) || (peer_lanes == nullptr) || count < 1 ||
        count > decoder_batch_max_lanes)
        throw std::invalid_argument("Invalid decoder batch width");
    const tp_verify_graph::DecodeInput input{primary_lanes, peer_lanes};
    if (capture && (tp != nullptr) &&
        ((tp->verification_capture_stream == nullptr) ||
         tp->verification_capture_stream == stream)) {
        const auto lay = tp_verify_graph::plan_decode(input, count);
        const auto fwd = [&](const BatchGraphLane* p, const BatchGraphLane* s) {
            const Bf16* embs[] = {embedding, peer.embedding};
            const BatchGraphLane* ls[] = {p, s};
            const int devs[] = {device, peer.device};
            const cudaStream_t strms[] = {stream, peer_stream};
            for (int r = 0; r < 2; ++r) {
                const DeviceScope scope(devs[r]);
                VerificationCopyRows out{};
                for (int i = 0; i < count; ++i)
                    out.destination[i] = ls[r][i].work->residual;
                check(gather_verification_embeddings(
                          embs[r], tp_verify_graph::binding(strms[r])->device->tokens, out, count,
                          strms[r]),
                      "Capture TP decode embeddings");
            }
            return forward_layers_tp(peer, p, s, count, stream, group, peer_stream,
                                     primary_partials, peer_partials);
        };
        bool replicated = false;
        if (tp_verify_graph::try_replay_graph(
                tp->verification_capture, tp->verification_capture_disabled,
                tp->verification_capture_stream, input, lay, {device, peer.device},
                {stream, peer_stream}, group, fwd, replicated, {nullptr, nullptr}))
            return true;
    }
    using forward_detail::embed_forward_lanes;
    embed_forward_lanes(embedding, primary_lanes, count, stream, "Look up token embedding");
    {
        const DeviceScope scope(peer.device);
        embed_forward_lanes(peer.embedding, peer_lanes, count, peer_stream,
                            "Look up peer token embedding");
    }
    forward_layers_tp(peer, primary_lanes, peer_lanes, count, stream, group, peer_stream,
                      primary_partials, peer_partials);
    return false;
}
}
