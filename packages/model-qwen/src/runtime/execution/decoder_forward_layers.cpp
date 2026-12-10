#include "sglang/decoder_verify.h"

#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/backend/tensor_parallel.h"

#include <algorithm>
#include <array>
#include <type_traits>

namespace sglang::decoder::forward_detail {

namespace {
struct LayerResidual {
    const Bf16* branch;
    Bf16* residual;
};
}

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

int balanced_groups(int total, int cap) {
    return (total + cap - 1) / cap;
}

int balanced_chunk(int total, int grps, int g) {
    return (total / grps) + static_cast<int>(g < total % grps);
}

template <typename Lane>
Bf16* const* output_override(const LayerBatch<Lane>& b, Bf16* Workspace::* out) {
    if (out == &Workspace::projected_attention)
        return b.attention_output;
    return out == &Workspace::hidden ? b.hidden_output : nullptr;
}

template <typename Lane>
Bf16* lane_output(const LayerBatch<Lane>& b, int i, Bf16* Workspace::* out) {
    const auto* ov = output_override(b, out);
    return ov ? ov[i] : workspace(b.lanes[i]).*out;
}

template <typename Lane> bool fuse_verify_activation(const LayerBatch<Lane>& b) {
    return std::is_same_v<Lane, VerificationRow> && b.count >= 1 && b.count <= fused_verify_rows &&
           (b.count == fused_verify_rows || b.singleton_verify_activation || b.tensor_parallel);
}

template <typename Lane> bool fuse_wide_verify_norm(const LayerBatch<Lane>& b) {
    static_assert(WideVerifyRmsQuantizeRows::capacity == max_wide_mtp_rows);
    return std::is_same_v<Lane, VerificationRow> && b.count > fused_verify_rows;
}

template <typename Lane> int verification_packet_count(const LayerBatch<Lane>& b, int first) {
    if constexpr (std::is_same_v<Lane, VerificationRow>) {
        if (b.lanes[first].binding || b.tensor_parallel)
            return tp_verify_graph::packet_rows(b.lanes + first, b.count - first);
    }
    return std::min(verification_packet_rows, b.count - first);
}

template <typename Lane> bool packs_activation(const LayerBatch<Lane>& b, int width) {
    return (fuse_verify_activation(b) || fuse_wide_verify_norm(b)) && width > 0 &&
           width <= intermediate_size && width % text_fp8_group_size == 0;
}

template <typename Lane>
TextFp8Activation projection_activation(const LayerBatch<Lane>& b, int i, int width) {
    if (b.projection_override != nullptr)
        return b.projection_override[i];
    auto act = workspace(b.lanes[i]).activation;
    if (packs_activation(b, width)) {
        static_assert(std::size_t{verification_packet_rows} * intermediate_size <=
                      vocab_size * sizeof(Bf16));
        auto* pk = b.packed_activation
                       ? b.packed_activation
                       : reinterpret_cast<std::uint8_t*>(workspace(b.lanes[0]).logits);
        act.values = pk + (static_cast<std::ptrdiff_t>(i) * width);
    }
    return act;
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

template <typename NarrowRows, typename WideRows, typename Lane, typename MakeRow,
          typename CallNarrow, typename CallWide>
void run_verify_rows(const LayerBatch<Lane>& b, const MakeRow& make_row,
                     const CallNarrow& call_narrow, const char* narrow_op,
                     const CallWide& call_wide, const char* wide_op) {
    if (fuse_verify_activation(b)) {
        NarrowRows rows{};
        for (int i = 0; i < b.count; ++i)
            rows.entries[i] = make_row(i);
        check(call_narrow(rows), narrow_op);
        return;
    }
    const int cap = b.packed_activation ? WideRows::capacity : verification_packet_rows;
    for (int f = 0; f < b.count; f += cap) {
        WideRows rows{};
        const int sz = std::min(b.count - f, cap);
        for (int i = 0; i < sz; ++i)
            rows.entries[i] = make_row(f + i);
        check(call_wide(rows, sz), wide_op);
    }
}

template <typename Lane>
void quantize_verify_rows(const LayerBatch<Lane>& b, Bf16* Workspace::* src, int width,
                          Bf16* Workspace::* up = nullptr) {
    run_verify_rows<VerifyQuantizeRows, WideVerifyQuantizeRows>(
        b,
        [&](int i) -> VerifyQuantizeRow {
            const auto& w = workspace(b.lanes[i]);
            return {w.*src, up ? w.*up : nullptr, projection_activation(b, i, width)};
        },
        [&](const VerifyQuantizeRows& r) {
            return b.count == fused_verify_rows
                       ? verify_quantize_fp8(r, width, b.stream)
                       : verify_quantize_partial_fp8(r, b.count, width, b.stream);
        },
        "Quantize verification activation",
        [&](const WideVerifyQuantizeRows& r, int sz) {
            return verify_quantize_fp8_wide(r, sz, width, b.stream);
        },
        "Quantize wide verification rows");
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
            const auto act = projection_activation(b, first + i, cols);
            entries[i] = {{act.values, act.scales}, lane_output(b, first + i, l.output)};
        }
        targets[t++] = {l.weight.values, l.weight.scales, l.weight.rows, entries[0].output};
    }
    auto* scratch = packs_activation(b, cols)
                        ? reinterpret_cast<Bf16*>(projection_activation(b, first, cols).values)
                        : workspace(b.lanes[first]).logits;
    static_assert(std::size_t{text_target_fp8_max_rows} * intermediate_size <=
                  vocab_size * sizeof(Bf16));
    const bool ragged = std::is_same_v<Lane, VerificationRow> && b.packed_activation &&
                        (!b.tensor_parallel ||
                         (rows > text_target_fp8_max_rows && rows < text_target_fp8_m80_rows));
    const bool ok_rows = rows <= text_target_fp8_max_rows || ragged ||
                         rows == text_target_fp8_m40_rows || rows == text_target_fp8_m80_rows ||
                         rows == text_target_fp8_m160_rows;
    if (tensor_core_lane(b, first) && ok_rows) {
        if (const auto st =
                try_target_fp8_tc(targets.data(), t, cols, ops.data(), rows, scratch, b.stream)) {
            check(*st, "Run target FP8 projection");
            return true;
        }
    }
    if (!allow_fb)
        return false;
    for (int i = 0; i < t; ++i)
        check(text_fp8_gemm(targets[i].weight, targets[i].weight_scales, targets[i].out_width, cols,
                            ops.data() + i * rows, rows, b.stream),
              "Run fallback target FP8 projection");
    return true;
}

template <typename Lane>
void project_verify_packets(const LayerBatch<Lane>& b, std::initializer_list<LayerProjection> ls,
                            int first, int size) {
    for (const int end = first + size; first < end;) {
        const int width = std::min(verification_packet_count(b, first), end - first);
        if (!project_target_chunk(b, ls, first, width, false)) {
            const int grps = balanced_groups(width, text_fp8_max_batch);
            for (int g = 0, r = first; g < grps; ++g) {
                const int rows = balanced_chunk(width, grps, g);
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

template <typename Lane, int Cap>
void try_balanced_chunks(const LayerBatch<Lane>& b, std::initializer_list<LayerProjection> ls,
                         int& first) {
    const int grps = balanced_groups(b.count, Cap);
    for (int g = 0; g < grps; ++g) {
        const int rows = balanced_chunk(b.count, grps, g);
        if (!project_target_chunk<Lane, Cap>(b, ls, first, rows, false))
            break;
        first += rows;
    }
}

template <typename Lane>
void project_target(const LayerBatch<Lane>& b, std::initializer_list<LayerProjection> ls) {
    constexpr bool ver = std::is_same_v<Lane, VerificationRow>;
    int first = 0;
    if constexpr (ver) {
        if (project_packed_verify(b, ls))
            return;
        if (b.count > text_fp8_max_batch)
            try_balanced_chunks<Lane, text_target_fp8_max_rows>(b, ls, first);
    } else if (batch_decode(b)) {
        try_balanced_chunks<Lane, text_target_fp8_single_tile_rows>(b, ls, first);
    }
    const int rem = b.count - first;
    const int grps = balanced_groups(rem, text_fp8_max_batch);
    for (int g = 0; first < b.count; ++g) {
        const int rows = ver ? balanced_chunk(rem, grps, g) : 1;
        project_target_chunk(b, ls, first, rows, true);
        first += rows;
    }
}

template <typename Lane> bool project_fused_mlp(const LayerBatch<Lane>& b, const Layer& layer) {
    if constexpr (!std::is_same_v<Lane, VerificationRow>)
        return false;
    const int rows = b.count;
    const int width = b.tensor_parallel ? intermediate_size / 2 : intermediate_size;
    if (rows < 1 || rows > text_target_fp8_m80_rows || layer.mlp_gate.columns != hidden_size ||
        layer.mlp_up.columns != hidden_size || layer.mlp_down.columns != width ||
        layer.mlp_gate.rows != width || layer.mlp_up.rows != width)
        return false;
    const int groups = width / text_fp8_group_size;
    const auto norm_bytes = static_cast<std::size_t>(rows) * hidden_size;
    const auto down_bytes = static_cast<std::size_t>(rows) * width;
    const auto scale_bytes = static_cast<std::size_t>(rows) * groups * sizeof(float);
    const auto total_bytes = norm_bytes + down_bytes + scale_bytes;
    std::uint8_t* base = nullptr;
    if (b.packed_activation != nullptr) {
        if (total_bytes > static_cast<std::size_t>(max_wide_mtp_rows) * intermediate_size)
            return false;
        base = b.packed_activation;
    } else {
        auto* logits = workspace(b.lanes[0]).logits;
        if (logits == nullptr || total_bytes > vocab_size * sizeof(Bf16))
            return false;
        base = reinterpret_cast<std::uint8_t*>(logits);
    }
    auto* dv = base + norm_bytes;
    auto* ds = reinterpret_cast<float*>(dv + down_bytes);
    std::array<TextFp8Activation, text_target_fp8_m80_rows> down{};
    std::array<TextFp8Activation, text_target_fp8_m80_rows> inputs{};
    for (int r = 0; r < rows; ++r) {
        inputs[r] = projection_activation(b, r, hidden_size);
        down[r] = {
            dv + (static_cast<std::ptrdiff_t>(r) * width),
            ds + (static_cast<std::ptrdiff_t>(r) * groups),
        };
    }
    const TextFp8DecodeTarget targets[] = {
        {layer.mlp_gate.values, layer.mlp_gate.scales, layer.mlp_gate.rows, nullptr},
        {layer.mlp_up.values, layer.mlp_up.scales, layer.mlp_up.rows, nullptr},
    };
    const auto res =
        try_target_fp8_gate_up(targets, hidden_size, {inputs.data(), down.data()}, rows, b.stream);
    if (!res)
        return false;
    check(*res, "Run fused target FP8 gate, up, and SwiGLU");
    auto proj = b;
    proj.projection_override = down.data();
    proj.project(layer.mlp_down, &Workspace::hidden);
    return true;
}

template <typename Lane> void run_mlp(const Layer& layer, const LayerBatch<Lane>& b) {
    const int inter = b.tensor_parallel ? intermediate_size / 2 : intermediate_size;
    if (fuse_verify_activation(b) || fuse_wide_verify_norm(b)) {
        if (project_fused_mlp(b, layer))
            return;
        b.project_group(
            {{layer.mlp_gate, &Workspace::mlp_gate}, {layer.mlp_up, &Workspace::mlp_up}});
        quantize_verify_rows(b, &Workspace::mlp_gate, inter, &Workspace::mlp_up);
        b.project(layer.mlp_down, &Workspace::hidden);
        return;
    }
    b.quantize(&Workspace::normalized, hidden_size);
    b.project_group({{layer.mlp_gate, &Workspace::mlp_gate}, {layer.mlp_up, &Workspace::mlp_up}});
    for (int i = 0; i < b.count; ++i) {
        const auto& w = workspace(b.lanes[i]);
        check(text_swiglu(w.mlp_gate, w.mlp_up, inter, w.mlp_gate, b.stream), "Apply SwiGLU");
    }
    b.quantize(&Workspace::mlp_gate, inter);
    b.project(layer.mlp_down, &Workspace::hidden);
}
}

template <typename Lane> GqaGeometry LayerBatch<Lane>::gqa_geometry() const {
    return tensor_parallel ? gqa_rank_geometry : gqa_full_geometry;
}

template <typename Lane> bool LayerBatch<Lane>::single_decode() const {
    if constexpr (std::is_same_v<Lane, BatchGraphLane>)
        return count == 1;
    else
        return count == 1 && lanes[0].mode == TextGdnMode::decode;
}

template <typename Lane> int LayerBatch<Lane>::projection_rows(int group) const {
    return balanced_chunk(count, balanced_groups(count, text_fp8_max_batch), group);
}

template <typename Lane>
void LayerBatch<Lane>::normalize(const Bf16* weight, const char* op,
                                 Bf16* Workspace::* branch) const {
    const auto* ov = output_override(*this, branch);
    const auto residuals = [&](int i, const Workspace& w) {
        return branch ? LayerResidual{ov ? ov[i] : w.*branch, w.residual}
                      : LayerResidual{w.residual, nullptr};
    };
    if (fuse_verify_activation(*this) || fuse_wide_verify_norm(*this)) {
        run_verify_rows<VerifyRmsQuantizeRows, WideVerifyRmsQuantizeRows>(
            *this,
            [&](int i) -> VerifyRmsQuantizeRow {
                const auto& w = workspace(lanes[i]);
                const auto [in, res] = residuals(i, w);
                return {in, res, w.normalized, projection_activation(*this, i, hidden_size)};
            },
            [&](const VerifyRmsQuantizeRows& r) {
                return count == fused_verify_rows
                           ? verify_rms_quantize(r, weight, stream)
                           : verify_rms_quantize_partial(r, count, weight, stream);
            },
            op,
            [&](const WideVerifyRmsQuantizeRows& r, int sz) {
                return verify_rms_quantize_wide(r, sz, weight, stream);
            },
            op);
        return;
    }
    for (int i = 0; i < count; ++i) {
        const auto& w = workspace(lanes[i]);
        const auto [in, res] = residuals(i, w);
        check(text_rms_norm(in, res, weight, hidden_size, w.normalized, res, stream), op);
    }
}

template <typename Lane> void LayerBatch<Lane>::quantize(Bf16* Workspace::* src, int width) const {
    if ((fuse_verify_activation(*this) || fuse_wide_verify_norm(*this)) &&
        width % text_fp8_group_size == 0) {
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
                            w.rows, w.columns, lane_output(*this, 0, out), stream),
              "Run FP8 projection");
        return;
    }
    std::array<TextFp8Projection, text_fp8_max_batch> projs{};
    for (int f = 0, g = 0; f < count; ++g) {
        const int rows = projection_rows(g);
        for (int i = 0; i < rows; ++i) {
            const auto a = projection_activation(*this, f + i, w.columns);
            projs[i] = {{a.values, a.scales}, lane_output(*this, f + i, out)};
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

template struct LayerBatch<ForwardLane>;
template Workspace& workspace<ForwardLane>(const ForwardLane&);
template struct LayerBatch<BatchGraphLane>;
template struct LayerBatch<VerificationRow>;

namespace {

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

template <typename Rows> Rows tp_mnnvl_rows(const LayerBatch<VerificationRow>& b) {
    Rows r{};
    r.count = b.count;
    for (int i = 0; i < b.count; ++i) {
        const auto& w = workspace(b.lanes[i]);
        const auto a = projection_activation(b, i, hidden_size);
        r.entries[i] = {w.residual, w.normalized, a.values, a.scales};
    }
    return r;
}

int capture_rows(const cudaStream_t streams[], int rows) {
    if (tp_verify_graph::binding(streams[0]) == nullptr)
        return 0;
    return tp_verify_graph::owns_collective(streams, rows) ? rows : -1;
}

template <int Width = 0> struct TpReduceNorm {
    using Rows =
        std::conditional_t<Width == 0, MnnvlRmsQuantizeRows, MnnvlWideRmsQuantizeRows<Width>>;
    TensorParallel* group = nullptr;
    cudaStream_t streams[2]{};
    std::size_t count = Width == 0 ? 0 : std::size_t{Width} * hidden_size;
    int capture = 0;
    bool fused = Width != 0;
    bool all_replicated = true;
    int fused_calls = 0;
    int ordinary_calls = 0;
    Rows rows[2]{};

    bool replicated() const {
        if constexpr (Width == 0)
            return all_replicated;
        constexpr int total = 2 * layer_count;
        return (fused_calls == total - 1 && ordinary_calls == 1) ||
               (fused_calls == 0 && ordinary_calls == total);
    }

    bool operator()(Bf16* const bufs[], const Bf16* g0, const Bf16* g1) {
        if (fused && g0 != nullptr) {
            const Bf16* gains[] = {g0, g1};
            if constexpr (Width == 0)
                fused = group->try_allreduce_rms_quantize(bufs, streams, rows, gains, capture,
                                                          tp_verify_graph::record_collective);
            else
                fused = group->try_allreduce_rms_quantize_wide(bufs, streams, rows, gains, capture,
                                                               tp_verify_graph::record_collective);
            if (fused) {
                all_replicated = false;
                ++fused_calls;
                return true;
            }
        }
        const auto route = group->allreduce_bf16(bufs, streams, count, capture,
                                                 tp_verify_graph::record_collective);
        if constexpr (Width == 0) {
            constexpr auto one_shot = static_cast<std::size_t>(tc_vocab_wide_rows) * hidden_size;
            all_replicated &= (count == one_shot && route == TpAllReduceRoute::mnnvl_one_shot) ||
                              (count == 2 * one_shot && route == TpAllReduceRoute::mnnvl_two_shot);
        } else {
            const auto expected = count <= static_cast<std::size_t>(wide_mtp_rows) * hidden_size
                                      ? TpAllReduceRoute::mnnvl_one_shot
                                      : TpAllReduceRoute::mnnvl_two_shot;
            ordinary_calls += static_cast<int>(route == expected);
        }
        return false;
    }
};

template <int Width, typename Run>
[[gnu::noinline]] bool tp_run_wide(TensorParallel& group, const LayerBatch<VerificationRow>& a,
                                   const LayerBatch<VerificationRow>& b, const Run& run) {
    TpReduceNorm<Width> r{
        &group,
        {a.stream, b.stream},
        static_cast<std::size_t>(a.count) * hidden_size,
    };
    r.rows[0] = tp_mnnvl_rows<MnnvlWideRmsQuantizeRows<Width>>(a);
    r.rows[1] = tp_mnnvl_rows<MnnvlWideRmsQuantizeRows<Width>>(b);
    r.capture = capture_rows(r.streams, a.count);
    run(r);
    return r.replicated();
}

template <typename Lane, typename Run>
bool tp_run_reductions(TensorParallel& group, const LayerBatch<Lane>& a, const LayerBatch<Lane>& b,
                       const Run& run) {
    if constexpr (std::is_same_v<Lane, VerificationRow>) {
        if (a.count > MnnvlRmsQuantizeRows::size && a.count <= 2 * wide_mtp_rows &&
            ((a.packed_activation && b.packed_activation) || a.count <= verification_packet_rows) &&
            packs_activation(a, hidden_size) && packs_activation(b, hidden_size)) {
            if (a.count <= wide_mtp_rows)
                return tp_run_wide<wide_mtp_rows>(group, a, b, run);
            return tp_run_wide<2 * wide_mtp_rows>(group, a, b, run);
        }
    }
    TpReduceNorm<0> r{
        &group,
        {a.stream, b.stream},
        static_cast<std::size_t>(a.count) * hidden_size,
    };
    r.capture = capture_rows(r.streams, a.count);
    if constexpr (std::is_same_v<Lane, VerificationRow>) {
        r.fused = a.count >= 1 && a.count <= MnnvlRmsQuantizeRows::size &&
                  packs_activation(a, hidden_size) && packs_activation(b, hidden_size);
        if (r.fused) {
            r.rows[0] = tp_mnnvl_rows<MnnvlRmsQuantizeRows>(a);
            r.rows[1] = tp_mnnvl_rows<MnnvlRmsQuantizeRows>(b);
        }
    }
    run(r);
    return r.replicated();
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
}

namespace sglang {
using namespace decoder;
using namespace decoder::forward_detail;

namespace {

template <typename Lane>
void run_forward_layers(const DecoderModel& m, const Lane* lanes, int count, cudaStream_t stream,
                        std::uint8_t* packed_activation = nullptr) {
    LayerBatch<Lane> b{lanes, count, stream, packed_activation};
    b.tensor_parallel = m.tp != nullptr;
    for (int i = 0; i < layer_count; ++i) {
        const auto& l = m.layers[i];
        const auto [full, bank] = qwen_text_model.layer_mapping(i);
        b.normalize(l.input_norm, "Normalize layer input", i == 0 ? nullptr : &Workspace::hidden);
        run_attention(l, b, full, bank);
        b.normalize(l.attention_norm, "Normalize post-attention residual",
                    &Workspace::projected_attention);
        run_mlp(l, b);
    }
}
}

void Decoder::Model::forward(const ForwardLane* lanes, int count, cudaStream_t stream) const {
    if (lanes == nullptr || count < 1 || count > decoder_batch_max_lanes)
        throw std::invalid_argument("Invalid decoder batch width");
    embed_forward_lanes(embedding, lanes, count, stream, "Look up token embedding");
    run_forward_layers(*this, lanes, count, stream);
}

void Decoder::Model::forward_verification_layers(const VerificationRow* rows, int count,
                                                 cudaStream_t stream,
                                                 std::uint8_t* packed_activation) const {
    run_forward_layers(*this, rows, count, stream, packed_activation);
}

void Decoder::Model::capture_batch_decode(const BatchGraphLane* lanes, int count,
                                          cudaStream_t stream) const {
    VerificationCopyRows embs{};
    for (int i = 0; i < count; ++i)
        embs.destination[i] = lanes[i].work->residual;
    check(gather_verification_embeddings(embedding, lanes[0].batch->tokens, embs, count, stream),
          "Look up bound decode embeddings");
    run_forward_layers(*this, lanes, count, stream);
    for (int i = 0; i < count; ++i)
        compute_logits(*lanes[i].work, stream, true, &lanes[i].binding->final_state);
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
    LayerBatch<Lane> b0{
        primary_lanes,       count,         stream, primary_packed, p_out.attention.data(),
        p_out.hidden.data(), tp != nullptr,
    };
    LayerBatch<Lane> b1{
        peer_lanes,          count,         peer_stream, peer_packed, q_out.attention.data(),
        q_out.hidden.data(), tp != nullptr,
    };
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
