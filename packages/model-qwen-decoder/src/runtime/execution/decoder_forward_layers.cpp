#include "sglang/runtime/execution/decoder_forward_layers.h"

#include "sglang/parallel/client.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/execution/tp_verify_graph.h"
#include "sglang/text/mtp/tc_vocab.h"

#include <algorithm>
#include <array>
#include <type_traits>

namespace sglang::decoder::forward_detail {

void project(Bf16Weight w, const Bf16* in, Bf16* out, cudaStream_t s) {
    check(text_bf16_gemv(w.values, in, w.rows, w.columns, out, s), "Run BF16 projection");
}

template <typename Lane> Workspace& workspace(const Lane& l) {
    return l.request->work;
}
Workspace& workspace(const VerificationRow& r) {
    return *r.work;
}
Workspace& workspace(const BatchGraphLane& l) {
    return *l.work;
}

void embed_forward_lanes(const Bf16* emb, const ForwardLane* lanes, int count, cudaStream_t s,
                         const char* op) {
    for (int i = 0; i < count; ++i) {
        const auto& l = lanes[i];
        auto* res = workspace(l).residual;
        if (l.feature != nullptr)
            copy_cuda_async(res, l.feature, hidden_size * sizeof(Bf16), cudaMemcpyDeviceToDevice, s,
                            "Substitute visual embedding");
        else
            check(text_embedding(emb, vocab_size, hidden_size, l.token_id, res, s), op);
    }
}

namespace {

template <typename Lane>
Bf16* const* output_override(const LayerBatch<Lane>& b, Bf16* Workspace::* out) {
    if (out == &Workspace::projected_attention)
        return b.attention_output;
    return out == &Workspace::hidden ? b.hidden_output : nullptr;
}

template <typename Lane> bool tensor_core_lane(const LayerBatch<Lane>& b, int i) {
    if constexpr (std::is_same_v<Lane, ForwardLane>)
        return b.lanes[i].mode == TextGdnMode::decode;
    return true;
}

template <typename Lane> bool batch_decode(const LayerBatch<Lane>& b) {
    if (b.count < 2 || b.count > decoder_batch_max_lanes)
        return false;
    if constexpr (std::is_same_v<Lane, ForwardLane>)
        return std::all_of(b.lanes, b.lanes + b.count,
                           [](const auto& l) { return l.mode == TextGdnMode::decode; });
    return std::is_same_v<Lane, BatchGraphLane>;
}

bool target_shape(Fp8Weight w) {
    return w.rows > 0 && w.rows <= intermediate_size && w.columns > 0 &&
           w.columns <= intermediate_size && w.rows % text_fp8_group_size == 0 &&
           w.columns % text_fp8_group_size == 0;
}

template <typename Lane>
void quantize_verify_rows(const LayerBatch<Lane>& b, Bf16* Workspace::* src, int width,
                          Bf16* Workspace::* up = nullptr) {
    if (b.fuse_verify_activation()) {
        VerifyQuantizeRows rows{};
        for (int i = 0; i < b.count; ++i) {
            const auto& w = workspace(b.lanes[i]);
            rows.entries[i] = {w.*src, up ? w.*up : nullptr, b.projection_activation(i, width)};
        }
        check(b.count == fused_verify_rows
                  ? verify_quantize_fp8(rows, width, b.stream)
                  : verify_quantize_partial_fp8(rows, b.count, width, b.stream),
              "Quantize verification activation");
        return;
    }
    const int cap =
        b.packed_activation ? WideVerifyQuantizeRows::capacity : verification_packet_rows;
    for (int f = 0; f < b.count; f += cap) {
        WideVerifyQuantizeRows rows{};
        const int sz = std::min(b.count - f, cap);
        for (int i = 0; i < sz; ++i) {
            const auto& w = workspace(b.lanes[f + i]);
            rows.entries[i] = {w.*src, up ? w.*up : nullptr, b.projection_activation(f + i, width)};
        }
        check(verify_quantize_fp8_wide(rows, sz, width, b.stream),
              "Quantize wide verification rows");
    }
}

template <typename Lane, int Cap = text_target_fp8_max_rows>
bool project_target_chunk(const LayerBatch<Lane>& b, std::initializer_list<LayerProjection> ls,
                          int first, int rows, bool allow_fb) {
    std::array<TextFp8Projection, std::size_t{text_decode_max_targets} * Cap> ops{};
    std::array<TextFp8DecodeTarget, text_decode_max_targets> targets{};
    const int cols = ls.begin()->weight.columns;
    int t = 0;
    for (const auto& l : ls) {
        auto* entries = ops.data() + t * rows;
        for (int i = 0; i < rows; ++i) {
            const auto act = b.projection_activation(first + i, cols);
            entries[i] = {{act.values, act.scales}, b.lane_output(first + i, l.output)};
        }
        const auto w = l.weight;
        targets[t++] = {w.values, w.scales, w.rows, entries[0].output};
    }
    auto* scratch = b.packs_projection_activation(cols)
                        ? reinterpret_cast<Bf16*>(b.projection_activation(first, cols).values)
                        : workspace(b.lanes[first]).logits;
    static_assert(std::size_t{text_target_fp8_max_rows} * intermediate_size <=
                  vocab_size * sizeof(Bf16));
    constexpr bool ver = std::is_same_v<Lane, VerificationRow>;
    const bool ragged = ver && b.packed_activation &&
                        (!b.tensor_parallel ||
                         (rows > text_target_fp8_max_rows && rows < text_target_fp8_m80_rows));
    const bool ok_rows = rows <= text_target_fp8_max_rows || ragged ||
                         rows == text_target_fp8_m40_rows || rows == text_target_fp8_m80_rows ||
                         rows == text_target_fp8_m160_rows;
    const auto st =
        tensor_core_lane(b, first) && ok_rows
            ? try_target_fp8_tc(targets.data(), t, cols, ops.data(), rows, scratch, b.stream)
            : std::nullopt;
    if (st) {
        check(*st, "Run target FP8 projection");
        return true;
    }
    if (!allow_fb)
        return false;
    for (int i = 0; i < t; ++i) {
        const auto& sp = targets[i];
        check(text_fp8_gemm(sp.weight, sp.weight_scales, sp.out_width, cols, ops.data() + i * rows,
                            rows, b.stream),
              "Run fallback target FP8 projection");
    }
    return true;
}

template <typename Lane>
void project_verify_packets(const LayerBatch<Lane>& b, std::initializer_list<LayerProjection> ls,
                            int first, int size) {
    for (const int end = first + size; first < end;) {
        const int width = std::min(b.verification_packet(first).count, end - first);
        if (!project_target_chunk(b, ls, first, width, false)) {
            const int grps = (width + text_fp8_max_batch - 1) / text_fp8_max_batch;
            for (int g = 0, r = first; g < grps; ++g) {
                const int rows = (width / grps) + static_cast<int>(g < width % grps);
                project_target_chunk(b, ls, r, rows, true);
                r += rows;
            }
        }
        first += width;
    }
}

bool project_packed_verify(const LayerBatch<VerificationRow>& b,
                           std::initializer_list<LayerProjection> ls) {
    if (b.packed_activation == nullptr)
        return false;
    const int n = b.count;
    if (b.tensor_parallel && n > text_target_fp8_max_rows && n < text_target_fp8_m40_rows &&
        project_target_chunk<VerificationRow, text_target_fp8_m40_rows>(b, ls, 0, n, false))
        return true;
    if (b.tensor_parallel && n > text_target_fp8_m40_rows && n < text_target_fp8_m80_rows &&
        project_target_chunk<VerificationRow, text_target_fp8_m80_rows>(b, ls, 0, n, false))
        return true;
    if (b.tensor_parallel && n % verification_packet_rows != 0)
        return false;
    if (project_target_chunk<VerificationRow, max_wide_mtp_rows>(b, ls, 0, n, false))
        return true;
    if (n % wide_mtp_rows == 0 && n > wide_mtp_rows) {
        for (int f = 0; f < n; f += wide_mtp_rows)
            if (!project_target_chunk<VerificationRow, wide_mtp_rows>(b, ls, f, wide_mtp_rows,
                                                                      false))
                project_verify_packets(b, ls, f, wide_mtp_rows);
    } else {
        project_verify_packets(b, ls, 0, n);
    }
    return true;
}

template <typename Lane>
void project_target(const LayerBatch<Lane>& b, std::initializer_list<LayerProjection> ls) {
    constexpr bool ver = std::is_same_v<Lane, VerificationRow>;
    int first = 0;
    if constexpr (ver) {
        if (project_packed_verify(b, ls))
            return;
    } else if (batch_decode(b)) {
        constexpr int cap = text_target_fp8_single_tile_rows;
        const int grps = (b.count + cap - 1) / cap;
        for (int g = 0; g < grps; ++g) {
            const int rows = (b.count / grps) + static_cast<int>(g < b.count % grps);
            if (!project_target_chunk<Lane, cap>(b, ls, first, rows, false))
                break;
            first += rows;
        }
    }
    if constexpr (ver) {
        const int grps = ((b.count - 1) / text_target_fp8_max_rows) + 1;
        for (int g = 0; g < grps && b.count > text_fp8_max_batch; ++g) {
            const int rows = (b.count / grps) + static_cast<int>(g < b.count % grps);
            if (!project_target_chunk(b, ls, first, rows, false))
                break;
            first += rows;
        }
    }
    const int rem = b.count - first;
    const int grps = (rem + text_fp8_max_batch - 1) / text_fp8_max_batch;
    for (int g = 0; first < b.count; ++g) {
        const int rows = ver ? (rem / grps) + static_cast<int>(g < rem % grps) : 1;
        project_target_chunk(b, ls, first, rows, true);
        first += rows;
    }
}

template <typename Lane> bool project_fused_mlp(const LayerBatch<Lane>& b, const Layer& layer) {
    if constexpr (!std::is_same_v<Lane, VerificationRow>)
        return false;
    constexpr int rows = text_target_fp8_m10_rows;
    constexpr int width = intermediate_size / 2;
    if (!b.tensor_parallel || b.count != rows || b.packed_activation ||
        layer.mlp_gate.columns != hidden_size || layer.mlp_up.columns != hidden_size ||
        layer.mlp_down.columns != width)
        return false;
    auto* logits = workspace(b.lanes[0]).logits;
    if (!logits)
        return false;
    constexpr int groups = width / text_fp8_group_size;
    constexpr int norm_bytes = rows * hidden_size;
    constexpr int down_bytes = rows * width;
    static_assert(norm_bytes % 16 == 0 && down_bytes % 16 == 0);
    static_assert(norm_bytes + down_bytes + (std::size_t{rows} * groups * sizeof(float)) <=
                  vocab_size * sizeof(Bf16));
    auto* dv = reinterpret_cast<std::uint8_t*>(logits) + norm_bytes;
    auto* ds = reinterpret_cast<float*>(dv + down_bytes);
    TextFp8Activation down[rows];
    TextFp8Activation inputs[rows];
    for (int r = 0; r < rows; ++r) {
        inputs[r] = b.projection_activation(r, hidden_size);
        down[r] = {
            dv + (static_cast<std::ptrdiff_t>(r) * width),
            ds + (static_cast<std::ptrdiff_t>(r) * groups),
        };
    }
    const TextFp8DecodeTarget targets[] = {
        {layer.mlp_gate.values, layer.mlp_gate.scales, layer.mlp_gate.rows, nullptr},
        {layer.mlp_up.values, layer.mlp_up.scales, layer.mlp_up.rows, nullptr},
    };
    const auto res = try_target_fp8_gate_up(targets, hidden_size, {inputs, down}, b.stream);
    if (!res)
        return false;
    check(*res, "Run fused target FP8 gate, up, and SwiGLU");
    auto proj = b;
    proj.projection_override = down;
    proj.project(layer.mlp_down, &Workspace::hidden);
    return true;
}
}

template <typename Lane> int LayerBatch<Lane>::gqa_attention_width() const {
    return tensor_parallel ? gqa_rank_geometry.query_heads * mxfp8_head_dim : text_gqa_q_width;
}
template <typename Lane> int LayerBatch<Lane>::gdn_attention_width() const {
    return tensor_parallel ? GdnLocal::value_width : text_gdn_value_width;
}
template <typename Lane> int LayerBatch<Lane>::gdn_gate_heads() const {
    return tensor_parallel ? GdnLocal::value_heads : text_gdn_value_heads;
}
template <typename Lane> int LayerBatch<Lane>::intermediate_width() const {
    return tensor_parallel ? intermediate_size / 2 : intermediate_size;
}
template <typename Lane> GqaGeometry LayerBatch<Lane>::gqa_geometry() const {
    return tensor_parallel ? gqa_rank_geometry : gqa_full_geometry;
}

template <typename Lane> Bf16* LayerBatch<Lane>::lane_output(int i, Bf16* Workspace::* out) const {
    const auto* ov = output_override(*this, out);
    return ov ? ov[i] : workspace(lanes[i]).*out;
}

template <typename Lane> LayerBatch<Lane> LayerBatch<Lane>::verification_packet(int first) const {
    auto pkt = *this;
    pkt.lanes += first;
    pkt.count = std::min(verification_packet_rows, count - first);
    if constexpr (std::is_same_v<Lane, VerificationRow>) {
        if (pkt.lanes->binding || tensor_parallel)
            pkt.count = tp_verify_graph::packet_rows(pkt.lanes, count - first);
    }
    return pkt;
}

template <typename Lane> bool LayerBatch<Lane>::single_decode() const {
    if constexpr (std::is_same_v<Lane, BatchGraphLane>)
        return count == 1;
    else
        return count == 1 && lanes[0].mode == TextGdnMode::decode;
}

template <typename Lane> bool LayerBatch<Lane>::fuse_verify_activation() const {
    return std::is_same_v<Lane, VerificationRow> &&
           (count == fused_verify_rows || singleton_verify_activation);
}

template <typename Lane> bool LayerBatch<Lane>::fuse_wide_verify_norm() const {
    static_assert(WideVerifyRmsQuantizeRows::capacity == max_wide_mtp_rows);
    return std::is_same_v<Lane, VerificationRow> && count > fused_verify_rows;
}

template <typename Lane> bool LayerBatch<Lane>::packs_projection_activation(int width) const {
    return (fuse_verify_activation() || fuse_wide_verify_norm()) && width > 0 &&
           width <= intermediate_size && width % text_fp8_group_size == 0;
}

template <typename Lane>
TextFp8Activation LayerBatch<Lane>::projection_activation(int i, int width) const {
    if (projection_override != nullptr)
        return projection_override[i];
    auto act = workspace(lanes[i]).activation;
    if (packs_projection_activation(width)) {
        static_assert(std::size_t{verification_packet_rows} * intermediate_size <=
                      vocab_size * sizeof(Bf16));
        auto* pk = (packed_activation != nullptr)
                       ? packed_activation
                       : reinterpret_cast<std::uint8_t*>(workspace(lanes[0]).logits);
        act.values = pk + (static_cast<std::ptrdiff_t>(i) * width);
    }
    return act;
}

template <typename Lane> int LayerBatch<Lane>::projection_rows(int group) const {
    const int grps = (count + text_fp8_max_batch - 1) / text_fp8_max_batch;
    return (count / grps) + static_cast<int>(group < count % grps);
}

template <typename Lane>
void LayerBatch<Lane>::normalize(const Bf16* weight, const char* op,
                                 Bf16* Workspace::* branch) const {
    const auto* ov = output_override(*this, branch);
    const auto residuals = [&](int i, const Workspace& w) {
        return branch ? LayerResidual{ov ? ov[i] : w.*branch, w.residual}
                      : LayerResidual{w.residual, nullptr};
    };
    const auto rms_row = [&](int i) -> VerifyRmsQuantizeRow {
        const auto& w = workspace(lanes[i]);
        const auto [in, res] = residuals(i, w);
        return {in, res, w.normalized, projection_activation(i, hidden_size)};
    };
    if (fuse_verify_activation()) {
        VerifyRmsQuantizeRows rows{};
        for (int i = 0; i < count; ++i)
            rows.entries[i] = rms_row(i);
        check(count == fused_verify_rows ? verify_rms_quantize(rows, weight, stream)
                                         : verify_rms_quantize_partial(rows, count, weight, stream),
              op);
        return;
    }
    if (fuse_wide_verify_norm()) {
        const int cap = (packed_activation != nullptr) ? WideVerifyRmsQuantizeRows::capacity
                                                       : verification_packet_rows;
        for (int f = 0; f < count; f += cap) {
            WideVerifyRmsQuantizeRows rows{};
            const int sz = std::min(count - f, cap);
            for (int i = 0; i < sz; ++i)
                rows.entries[i] = rms_row(f + i);
            check(verify_rms_quantize_wide(rows, sz, weight, stream), op);
        }
        return;
    }
    for (int i = 0; i < count; ++i) {
        const auto& w = workspace(lanes[i]);
        const auto [in, res] = residuals(i, w);
        check(text_rms_norm(in, res, weight, hidden_size, w.normalized, res, stream), op);
    }
}

template <typename Lane> void LayerBatch<Lane>::quantize(Bf16* Workspace::* src, int width) const {
    if ((fuse_verify_activation() || fuse_wide_verify_norm()) && width % text_fp8_group_size == 0) {
        quantize_verify_rows(*this, src, width);
        return;
    }
    if constexpr (!std::is_same_v<Lane, VerificationRow>) {
        if (single_decode()) {
            const auto& w = workspace(lanes[0]);
            check(decode_quantize_fp8(w.*src, width, w.activation, stream),
                  "Quantize decode projection input");
            return;
        }
    }
    if (batch_decode(*this)) {
        TextFp8QuantizeRow rows[decoder_batch_max_lanes];
        for (int i = 0; i < count; ++i)
            rows[i] = {workspace(lanes[i]).*src, workspace(lanes[i]).activation};
        check(text_quantize_fp8(rows, count, width, stream), "Quantize decode projection inputs");
        return;
    }
    for (int i = 0; i < count; ++i) {
        const auto& w = workspace(lanes[i]);
        check(text_quantize_fp8(w.*src, width, w.activation, stream), "Quantize projection input");
    }
}

template <typename Lane> void LayerBatch<Lane>::project(Fp8Weight w, Bf16* Workspace::* out) const {
    if ((count > 1 || tensor_core_lane(*this, 0)) && target_shape(w)) {
        project_target(*this, {{w, out}});
        return;
    }
    if (count == 1) {
        const auto& wk = workspace(lanes[0]);
        check(text_fp8_gemv(w.values, w.scales, {wk.activation.values, wk.activation.scales},
                            w.rows, w.columns, lane_output(0, out), stream),
              "Run FP8 projection");
        return;
    }
    std::array<TextFp8Projection, text_fp8_max_batch> projs{};
    for (int f = 0, g = 0; f < count; ++g) {
        const int rows = projection_rows(g);
        for (int i = 0; i < rows; ++i) {
            const auto a = projection_activation(f + i, w.columns);
            projs[i] = {{a.values, a.scales}, lane_output(f + i, out)};
        }
        check(text_fp8_gemm(w.values, w.scales, w.rows, w.columns, projs.data(), rows, stream),
              "Run batched FP8 projection");
        f += rows;
    }
}

template <typename Lane>
void LayerBatch<Lane>::project_group(std::initializer_list<LayerProjection> ls) const {
    const int cols = ls.begin()->weight.columns;
    if ((count > 1 || tensor_core_lane(*this, 0)) &&
        std::all_of(ls.begin(), ls.end(), [cols](const auto& l) {
            return target_shape(l.weight) && l.weight.columns == cols;
        })) {
        project_target(*this, ls);
        return;
    }
    for (const auto& l : ls)
        project(l.weight, l.output);
}

template <typename Lane> void run_mlp(const Layer& layer, const LayerBatch<Lane>& b) {
    const bool narrow = b.fuse_verify_activation();
    const bool wide = b.fuse_wide_verify_norm();
    if (narrow || wide) {
        if (wide && project_fused_mlp(b, layer))
            return;
        b.project_group(
            {{layer.mlp_gate, &Workspace::mlp_gate}, {layer.mlp_up, &Workspace::mlp_up}});
        quantize_verify_rows(b, &Workspace::mlp_gate, b.intermediate_width(), &Workspace::mlp_up);
        b.project(layer.mlp_down, &Workspace::hidden);
        return;
    }
    b.quantize(&Workspace::normalized, hidden_size);
    b.project_group({{layer.mlp_gate, &Workspace::mlp_gate}, {layer.mlp_up, &Workspace::mlp_up}});
    for (int i = 0; i < b.count; ++i) {
        const auto& w = workspace(b.lanes[i]);
        check(text_swiglu(w.mlp_gate, w.mlp_up, b.intermediate_width(), w.mlp_gate, b.stream),
              "Apply SwiGLU");
    }
    b.quantize(&Workspace::mlp_gate, b.intermediate_width());
    b.project(layer.mlp_down, &Workspace::hidden);
}

template struct LayerBatch<ForwardLane>;
template Workspace& workspace<ForwardLane>(const ForwardLane&);
template void run_mlp<ForwardLane>(const Layer&, const LayerBatch<ForwardLane>&);
template struct LayerBatch<BatchGraphLane>;
template void run_mlp<BatchGraphLane>(const Layer&, const LayerBatch<BatchGraphLane>&);
template struct LayerBatch<VerificationRow>;
template void run_mlp<VerificationRow>(const Layer&, const LayerBatch<VerificationRow>&);
}

namespace sglang {
namespace {

using namespace decoder;
using namespace decoder::forward_detail;

struct TpOutputRows {
    std::array<Bf16*, tp_max_forward_lanes> attention{};
    std::array<Bf16*, tp_max_forward_lanes> hidden{};
    TpOutputRows(const TpPartials& p, int n) {
        for (int i = 0; i < n; ++i) {
            const auto off = static_cast<std::ptrdiff_t>(i) * hidden_size;
            attention[i] = p.attention + off;
            hidden[i] = p.hidden + off;
        }
    }
};

template <typename Lane>
LayerBatch<Lane> tp_batch(const Lane* lanes, int n, cudaStream_t s, const TpOutputRows& out,
                          bool tp, std::uint8_t* packed) {
    LayerBatch<Lane> b{lanes, n, s, packed, out.attention.data(), out.hidden.data(), tp};
    return b;
}

template <typename Rows = MnnvlRmsQuantizeRows>
Rows tp_mnnvl_rows(const LayerBatch<VerificationRow>& b) {
    Rows r{};
    if constexpr (std::is_same_v<Rows, MnnvlRmsQuantizeRows>)
        r.count = b.count;
    for (int i = 0; i < b.count; ++i) {
        const auto& w = workspace(b.lanes[i]);
        const auto a = b.projection_activation(i, hidden_size);
        r.entries[i] = {w.residual, w.normalized, {a.values, a.scales}};
    }
    return r;
}

int capture_rows(const cudaStream_t streams[], int rows) {
    if (tp_verify_graph::binding(streams[0]) == nullptr)
        return 0;
    return tp_verify_graph::owns_collective(streams, rows) ? rows : -1;
}

struct TpReduceNorm {
    TensorParallel* group = nullptr;
    cudaStream_t streams[2]{};
    std::size_t count = 0;
    int capture = 0;
    bool fused = false;
    bool all_replicated = true;
    MnnvlRmsQuantizeRows rows[2]{};

    template <typename Lane> void prepare(const LayerBatch<Lane>& a, const LayerBatch<Lane>& b) {
        if constexpr (std::is_same_v<Lane, VerificationRow>) {
            fused = (a.count == MnnvlRmsQuantizeRows::size ||
                     (a.singleton_verify_activation && b.singleton_verify_activation)) &&
                    a.packs_projection_activation(hidden_size) &&
                    b.packs_projection_activation(hidden_size);
            if (fused) {
                rows[0] = tp_mnnvl_rows(a);
                rows[1] = tp_mnnvl_rows(b);
            }
        }
    }

    bool operator()(Bf16* const bufs[], const Bf16* g0, const Bf16* g1) {
        if (fused && (g0 != nullptr)) {
            const Bf16* gains[] = {g0, g1};
            fused = group->try_allreduce_rms_quantize(bufs, streams, rows, gains, capture,
                                                      tp_verify_graph::record_collective);
            if (fused) {
                all_replicated = false;
                return true;
            }
        }
        constexpr auto one_shot = static_cast<std::size_t>(tc_vocab_wide_rows) * hidden_size;
        const auto route = group->allreduce_bf16(bufs, streams, count, capture,
                                                 tp_verify_graph::record_collective);
        all_replicated &= (count == one_shot && route == TpAllReduceRoute::mnnvl_one_shot) ||
                          (count == 2 * one_shot && route == TpAllReduceRoute::mnnvl_two_shot);
        return false;
    }
};

template <int Width> struct TpWideReduceNorm {
    TensorParallel* group = nullptr;
    cudaStream_t streams[2]{};
    MnnvlWideRmsQuantizeRows<Width> rows[2];
    int capture = 0;
    bool fused = true;
    int fused_calls = 0;
    int ordinary_calls = 0;

    bool replicated() const {
        constexpr int total = 2 * layer_count;
        return (fused_calls == total - 1 && ordinary_calls == 1) ||
               (fused_calls == 0 && ordinary_calls == total);
    }

    bool operator()(Bf16* const bufs[], const Bf16* g0, const Bf16* g1) {
        if (fused && (g0 != nullptr)) {
            const Bf16* gains[] = {g0, g1};
            fused = group->try_allreduce_rms_quantize_wide(bufs, streams, rows, gains, capture,
                                                           tp_verify_graph::record_collective);
            if (fused) {
                ++fused_calls;
                return true;
            }
        }
        const auto route = group->allreduce_bf16(bufs, streams, std::size_t{Width} * hidden_size,
                                                 capture, tp_verify_graph::record_collective);
        constexpr auto expected = Width == wide_mtp_rows ? TpAllReduceRoute::mnnvl_one_shot
                                                         : TpAllReduceRoute::mnnvl_two_shot;
        ordinary_calls += static_cast<int>(route == expected);
        return false;
    }
};

template <int Width, typename Run>
[[gnu::noinline]] bool tp_run_wide(TensorParallel& group, const LayerBatch<VerificationRow>& a,
                                   const LayerBatch<VerificationRow>& b, const Run& run) {
    using Rows = MnnvlWideRmsQuantizeRows<Width>;
    TpWideReduceNorm<Width> r{
        &group,
        {a.stream, b.stream},
        {tp_mnnvl_rows<Rows>(a), tp_mnnvl_rows<Rows>(b)},
    };
    r.capture = capture_rows(r.streams, Width);
    run(r);
    return r.replicated();
}

template <typename Lane, typename Run>
bool tp_run_reductions(TensorParallel& group, const LayerBatch<Lane>& a, const LayerBatch<Lane>& b,
                       const Run& run) {
    if constexpr (std::is_same_v<Lane, VerificationRow>) {
        if (a.packed_activation && b.packed_activation &&
            a.packs_projection_activation(hidden_size) &&
            b.packs_projection_activation(hidden_size)) {
            if (a.count == wide_mtp_rows)
                return tp_run_wide<wide_mtp_rows>(group, a, b, run);
            if (a.count == 2 * wide_mtp_rows)
                return tp_run_wide<2 * wide_mtp_rows>(group, a, b, run);
        }
    }
    TpReduceNorm r{&group, {a.stream, b.stream}, static_cast<std::size_t>(a.count) * hidden_size};
    r.capture = capture_rows(r.streams, a.count);
    r.prepare(a, b);
    run(r);
    return r.all_replicated;
}

template <typename Lane>
void tp_scatter(LayerBatch<Lane>& b, int n, cudaStream_t s, const Bf16* reduced) {
    if constexpr (std::is_same_v<Lane, VerificationRow>) {
        static_assert(tp_max_forward_lanes <= VerificationCopyRows::capacity);
        VerificationCopyRows dst{};
        for (int i = 0; i < n; ++i)
            dst.destination[i] = workspace(b.lanes[i]).hidden;
        check(scatter_verification_hidden(reduced, dst, n, s),
              "Scatter tensor-parallel verification hidden states");
    } else {
        for (int i = 0; i < n; ++i)
            copy_cuda_async(workspace(b.lanes[i]).hidden,
                            reduced + (static_cast<std::ptrdiff_t>(i) * hidden_size),
                            hidden_size * sizeof(Bf16), cudaMemcpyDeviceToDevice, s,
                            "Scatter tensor-parallel hidden state");
    }
}

template <typename Lane>
void run_attention(const Layer& layer, const LayerBatch<Lane>& b, bool full, int bank) {
    if (full)
        run_gqa(layer.gqa, b, bank);
    else
        run_gdn(layer.gdn, b, bank);
}

template <typename Lane, typename Reduce>
void tp_forward_layers(const Layer* layers0, const LayerBatch<Lane>& b0, const Layer* layers1,
                       int peer_device, const LayerBatch<Lane>& b1, const TpPartials& p0,
                       const TpPartials& p1, Reduce& reduce) {
    Bf16* const att[] = {p0.attention, p1.attention};
    Bf16* const hid[] = {p0.hidden, p1.hidden};
    bool in_fused = false;
    for (int i = 0; i < layer_count; ++i) {
        const auto [full, bank] = qwen_text_model.layer_mapping(i);
        const auto& l0 = layers0[i];
        const auto& l1 = layers1[i];
        const auto br = i == 0 ? nullptr : &Workspace::hidden;
        if (!in_fused)
            b0.normalize(l0.input_norm, "Normalize layer input", br);
        {
            const DeviceScope peer_scope(peer_device);
            if (!in_fused)
                b1.normalize(l1.input_norm, "Normalize peer layer input", br);
            run_attention(l1, b1, full, bank);
        }
        run_attention(l0, b0, full, bank);
        const bool att_fused = reduce(att, l0.attention_norm, l1.attention_norm);
        if (!att_fused)
            b0.normalize(l0.attention_norm, "Normalize attention output",
                         &Workspace::projected_attention);
        {
            const DeviceScope peer_scope(peer_device);
            if (!att_fused)
                b1.normalize(l1.attention_norm, "Normalize peer attention output",
                             &Workspace::projected_attention);
            run_mlp(l1, b1);
        }
        run_mlp(l0, b0);
        const bool last = i + 1 == layer_count;
        in_fused = reduce(hid, last ? nullptr : layers0[i + 1].input_norm,
                          last ? nullptr : layers1[i + 1].input_norm);
    }
}
}

void Decoder::Model::forward(const ForwardLane* lanes, int count, cudaStream_t stream) const {
    if ((lanes == nullptr) || count < 1 || count > decoder_batch_max_lanes)
        throw std::invalid_argument("Invalid decoder batch width");
    embed_forward_lanes(embedding, lanes, count, stream, "Look up token embedding");
    forward_layers(lanes, count, stream);
}

void Decoder::Model::forward_verification_layers(const VerificationRow* rows, int count,
                                                 cudaStream_t stream,
                                                 std::uint8_t* packed_activation) const {
    forward_layers(rows, count, stream, packed_activation);
}

void Decoder::Model::capture_batch_decode(const BatchGraphLane* lanes, int count,
                                          cudaStream_t stream) const {
    VerificationCopyRows embs{};
    for (int i = 0; i < count; ++i)
        embs.destination[i] = lanes[i].work->residual;
    check(gather_verification_embeddings(embedding, lanes[0].batch->tokens, embs, count, stream),
          "Look up bound decode embeddings");
    forward_layers(lanes, count, stream);
    for (int i = 0; i < count; ++i)
        compute_logits(*lanes[i].work, stream, true, &lanes[i].binding->final_state);
}

template <typename Lane>
void Decoder::Model::forward_layers(const Lane* lanes, int count, cudaStream_t stream,
                                    std::uint8_t* packed_activation) const {
    LayerBatch<Lane> b{lanes, count, stream, packed_activation};
    b.tensor_parallel = tp != nullptr;
    for (int i = 0; i < layer_count; ++i) {
        const auto& l = layers[i];
        const auto [full, bank] = qwen_text_model.layer_mapping(i);
        b.normalize(l.input_norm, "Normalize layer input", i == 0 ? nullptr : &Workspace::hidden);
        run_attention(l, b, full, bank);
        b.normalize(l.attention_norm, "Normalize post-attention residual",
                    &Workspace::projected_attention);
        run_mlp(l, b);
    }
}

template <typename Lane>
bool Decoder::Model::forward_layers_tp(const Model& peer, const Lane* primary_lanes,
                                       const Lane* peer_lanes, int count, cudaStream_t stream,
                                       TensorParallel& group, cudaStream_t peer_stream,
                                       const TpPartials& primary_partials,
                                       const TpPartials& peer_partials,
                                       std::uint8_t* primary_packed, std::uint8_t* peer_packed,
                                       bool singleton_verify) const {
    if (!primary_lanes || !peer_lanes || count < 1 || count > tp_max_forward_lanes)
        throw std::invalid_argument("Invalid tensor-parallel batch width");
    static_assert(tp_max_forward_lanes >= verification_packet_rows);
    const TpOutputRows p_out(primary_partials, count);
    const TpOutputRows q_out(peer_partials, count);
    auto b0 = tp_batch(primary_lanes, count, stream, p_out, tp != nullptr, primary_packed);
    auto b1 = tp_batch(peer_lanes, count, peer_stream, q_out, tp != nullptr, peer_packed);
    if constexpr (std::is_same_v<Lane, VerificationRow>) {
        b0.singleton_verify_activation = b1.singleton_verify_activation =
            singleton_verify && count >= 3 && count <= fused_verify_rows && b0.tensor_parallel &&
            b1.tensor_parallel && !primary_packed && !peer_packed && !primary_lanes[0].binding &&
            !peer_lanes[0].binding;
    }
    const bool rep = tp_run_reductions(group, b0, b1, [&](auto& red) {
        tp_forward_layers(layers.data(), b0, peer.layers.data(), peer.device, b1, primary_partials,
                          peer_partials, red);
    });
    tp_scatter(b0, count, stream, primary_partials.hidden);
    DeviceScope peer_scope(peer.device);
    tp_scatter(b1, count, peer_stream, peer_partials.hidden);
    peer_scope.restore();
    return rep;
}

template bool Decoder::Model::forward_layers_tp<ForwardLane>(
    const Model&, const ForwardLane*, const ForwardLane*, int, cudaStream_t, TensorParallel&,
    cudaStream_t, const TpPartials&, const TpPartials&, std::uint8_t*, std::uint8_t*, bool) const;
template bool Decoder::Model::forward_layers_tp<BatchGraphLane>(
    const Model&, const BatchGraphLane*, const BatchGraphLane*, int, cudaStream_t, TensorParallel&,
    cudaStream_t, const TpPartials&, const TpPartials&, std::uint8_t*, std::uint8_t*, bool) const;
template bool Decoder::Model::forward_layers_tp<VerificationRow>(
    const Model&, const VerificationRow*, const VerificationRow*, int, cudaStream_t,
    TensorParallel&, cudaStream_t, const TpPartials&, const TpPartials&, std::uint8_t*,
    std::uint8_t*, bool) const;
}
