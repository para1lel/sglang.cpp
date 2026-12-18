#pragma once
#include "sglang/abi/gpu_runtime.h"
#include "sglang/abi/tokenizer.h"
#include "sglang/ops/deepseek_v41.h"
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>
namespace sglang::deepseek_v41 {
struct TokenizerBinding {
    const SglangTokenizerV2* api = nullptr;
    SglangTokenizerHandleV2* handle = nullptr;
};
inline constexpr int max_ranks = 8, hidden_width = 5120, vocabulary = 129280,
                     max_positions = 1048576, target_layers = 40, target_mega_sms = 148,
                     engram_lookbacks = 4, engram_heads = 8, engram_columns = 24,
                     engram_row_width = 256, engram_scale_width = 8, ordinary_sample_host = -2,
                     draft_block_size = 5, draft_window = 128, draft_output_groups = 8,
                     draft_output_reduction = 4096, draft_output_width = 8192;
inline constexpr float rms_epsilon = 1e-20F;
namespace detail {
struct EngramHostTable;
inline constexpr int32_t draft_layers = 3;
inline constexpr std::array<int32_t, 18> kFusedBkts{
    0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 24, 32, 36, 40, 48, 56, 64,
};
inline constexpr std::array<int32_t, 12> kCtxBkts{
    8, 16, 24, 32, 48, 64, 96, 144, 192, 256, 320, 384,
};
struct DraftMetaLayout {
    size_t act, dr, an, pos, sp, ho, total;
};
DraftMetaLayout draft_meta_layout(size_t cap) noexcept;
size_t fused_bkt_idx(int32_t n) noexcept;
size_t ctx_bkt_idx(int32_t n) noexcept;
std::shared_ptr<CUgraphExec_st> capture_tp_exec(int32_t dev, cudaStream_t s,
                                                const std::function<void()>& fn);
}
inline constexpr std::array engram_layers{1, 14};
inline constexpr std::array<uint32_t, engram_layers.size()> engram_rows{384006168, 384016682};
inline constexpr int engram_background_ctas = 12, engram_l14_prefetch_ctas = 6,
                     engram_l1_small_ctas = 8, engram_l1_large_ctas = 12;
void check_cuda(cudaError_t r);
void check_cuda(cudaError_t r, std::string_view op);
void copy_h2d(void* d, size_t n, const void* s, cudaStream_t st);
void copy_d2d(void* d, size_t n, const void* s, cudaStream_t st);
void copy_d2h(void* d, size_t n, const void* s, cudaStream_t st);
void fill_async(void* d, int v, size_t n, cudaStream_t st);
struct DeviceGuard {
    explicit DeviceGuard(int d);
    ~DeviceGuard();
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
    DeviceGuard(DeviceGuard&&) = delete;
    DeviceGuard& operator=(DeviceGuard&&) = delete;
    int previous_ = -1;
    bool changed_ = false;
};
struct DevicePool;
struct DevicePools {
    DevicePools(SglangCapabilityV1 exec, std::span<const int> devs, double util);
    void commit(size_t bytes, std::span<const cudaStream_t> st);
    size_t available(size_t rank) const;
    void quarantine() const noexcept;
    const std::shared_ptr<DevicePool>& for_device(int d) const;
    std::vector<std::shared_ptr<DevicePool>> pools_;
};
struct DevicePoolScope {
    explicit DevicePoolScope(const DevicePools& p) noexcept;
    ~DevicePoolScope();
    DevicePoolScope(const DevicePoolScope&) = delete;
    DevicePoolScope& operator=(const DevicePoolScope&) = delete;
    DevicePoolScope(DevicePoolScope&&) = delete;
    DevicePoolScope& operator=(DevicePoolScope&&) = delete;
    const DevicePools* previous_;
};
const DevicePools* current_device_pools() noexcept;
class RankLaunchPool;
size_t workspace_backing_bytes(size_t bytes) noexcept;
struct DeviceBuffer {
    DeviceBuffer();
    DeviceBuffer(int d, size_t n);
    ~DeviceBuffer();
    DeviceBuffer(DeviceBuffer&& o) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void* data() const noexcept;
    uint8_t* bytes() const noexcept;
    size_t size() const noexcept;
    void reserve(int d, size_t n);
    void release() noexcept;
    void* data_ = nullptr;
    size_t size_ = 0;
    std::shared_ptr<DevicePool> pool_;
};
struct DeviceStream {
    explicit DeviceStream(int d);
    cudaStream_t get() const noexcept;
    void synchronize() const;
    int device_;
    std::shared_ptr<CUstream_st> stream_;
};
class WeightStorage;
struct MegaMoeWeights;
struct RankWeights {
    const Matrix& at(std::string_view name) const;
    const Matrix* find(std::string_view name) const noexcept;
    const MegaMoeWeights* packed_ffn(std::string_view layer) const noexcept;
    size_t bytes() const noexcept;
    int device() const noexcept;
    std::map<std::string, Matrix, std::less<>> tensors_;
    std::shared_ptr<WeightStorage> storage_;
    std::array<std::shared_ptr<const detail::EngramHostTable>, engram_layers.size()> engram_host_;
};
struct ParallelConfig {
    int32_t tp = 1, dp = 4, ep = 4;
};
int32_t world_size(ParallelConfig par) noexcept;
struct TpShardKey {
    int32_t layer, rank, tp_size;
};
int32_t tp_layer_inter(TpShardKey key) noexcept;
int32_t tp_layer_inter_offset(TpShardKey key) noexcept;
struct PinnedAlloc {
    int dev;
    size_t bytes;
};
struct PinnedStaging {
    PinnedStaging();
    ~PinnedStaging();
    PinnedStaging(const PinnedStaging&) = delete;
    PinnedStaging& operator=(const PinnedStaging&) = delete;
    PinnedStaging(PinnedStaging&& other) noexcept;
    PinnedStaging& operator=(PinnedStaging&& other) noexcept;
    void reserve(PinnedAlloc req);
    uint8_t* acquire(PinnedAlloc req);
    void record(int dev, cudaStream_t s);
    struct Slot {
        void* ptr = nullptr;
        size_t cap = 0;
        cudaEvent_t done = nullptr;
        int dev = -1;
        bool busy = false;
    };
    std::array<Slot, 2> slots{};
    unsigned cur = 0;
};
struct EngramOffloadInfo {
    bool enabled = false;
    std::string_view backing = "hbm";
    int numa_node = -1;
    int numa_copies = 0;
    std::array<int, max_ranks> numa_nodes{};
    size_t host_bytes = 0;
    bool huge_pages = false;
    std::string_view huge_page_evidence = "disabled";
    size_t vmm_alignment_bytes = 0;
};
struct Checkpoint {
    Checkpoint(const std::filesystem::path& dir, std::span<const int> devs, bool draft,
               SglangCapabilityV1 exec, double util, ParallelConfig parallel,
               bool engram_host_offload = true);
    EngramOffloadInfo engram_offload() const noexcept;
    const RankWeights& rank(size_t r) const;
    const std::string& identity() const noexcept;
    ParallelConfig parallel() const noexcept;
    std::array<RankWeights, max_ranks> ranks_;
    std::string identity_;
    ParallelConfig parallel_{};
};
struct DecodeGraph {
    DecodeGraph(int d, cudaStream_t s);
    bool capture(const std::function<void()>& enqueue);
    bool capture_switch(const int32_t* act, int32_t f, int32_t l,
                        const std::function<void(int32_t)>& enqueue);
    void launch() const;
    int device_;
    cudaStream_t stream_;
    std::shared_ptr<CUgraphExec_st> exec_;
};
struct DecodeBucket {
    int32_t rows = 0;
    bool retained_decode = false;
    std::unique_ptr<DecodeGraph> graph;
    std::unique_ptr<DecodeGraph> graph_ret;
};
enum class MhcBranch { attention, ffn };
struct MhcWeights {
    const float *projection = nullptr, *scale = nullptr, *base = nullptr;
    const void *norm = nullptr, *packed = nullptr;
    std::shared_ptr<DeviceBuffer> packed_owner;
};
MhcWeights load_mhc(const RankWeights& w, std::string_view pfx, MhcBranch br);
size_t mhc_tf32_scratch_bytes(int rows) noexcept;
void mhc_mix_tf32(const MhcWeights& w, const void* res, float* cur, float* dots, int rows,
                  cudaStream_t s);
void begin_mhc(const MhcWeights& w, const void* res, const float* prev, float* cur, void* in,
               int rows, cudaStream_t s, MhcPrecision prec = MhcPrecision::fp32,
               float* scratch = nullptr);
void finish_mhc(const void* out, void* res, const float* cur, int rows, cudaStream_t s);
struct MhcPrenormBatch {
    const void* residual = nullptr;
    const float* previous = nullptr;
    float* current = nullptr;
    void* input = nullptr;
    int rows = 0;
    cudaStream_t stream = nullptr;
    float* scratch = nullptr;
};
struct MhcFp8Out {
    uint8_t* values = nullptr;
    uint8_t* row_scales = nullptr;
    uint8_t* swizzled_scales = nullptr;
    const int32_t* req_rows = nullptr;
};
void mhc_shifted(const MhcWeights& w, const MhcPrenormBatch& b);
bool mhc_shifted_fp8(const MhcWeights& w, const MhcPrenormBatch& b, MhcFp8Out fp8);
bool mhc_shifted_post(const MhcWeights& w, const MhcPrenormBatch& b, const void* br, void* post);
bool mhc_shifted_post_fp8(const MhcWeights& w, const MhcPrenormBatch& b, const void* br, void* post,
                          MhcFp8Out fp8);
bool mhc_ar_shifted_supported(int rows) noexcept;
bool mhc_ar_shifted_post(const MhcWeights& w, const MhcPrenormBatch& b, const void* br, void* post,
                         const SglangGpuMnnvlHandlesV2& ar, int rank);
struct FfnWeights {
    Matrix router{};
    const float *bias{}, *image_bias{};
    int local_experts{}, top_k{};
    const MegaMoeWeights* packed{};
};
struct FfnWorkspace {
    size_t device_bytes() const noexcept;
    DeviceBuffer logits, routing;
};
struct FfnRank {
    const FfnWeights* weights{};
    FfnWorkspace* workspace{};
    int device{};
    cudaStream_t stream{};
    int rows{};
    const void* input{};
    void* output{};
    const uint16_t* image_mask = nullptr;
    int output_capacity = 0;
    bool prequantized = false;
};
struct FfnRoutes {
    int32_t* ids;
    float* weights;
};
void launch_ffn_gate(const FfnRank& r, FfnRoutes routes);
void reserve_ffn_gate(const FfnRank& r);
FfnWeights load_ffn(const RankWeights& w, std::string_view pfx, int r);
void enable_mega_moe_peers(std::span<const int> devices);
enum class ExpertProjection { gate, up, down };
enum class MegaMoePass { target, draft };
struct MegaMoeWeights {
    MegaMoeWeights(int d, int local_experts, int routed_inter = 2304, int shared_inter = 2304);
    size_t bytes() const noexcept;
    int experts() const noexcept;
    int routed_inter() const noexcept;
    int shared_inter() const noexcept;
    void upload(DeviceBuffer& staging, int exp, ExpertProjection p, std::string_view v,
                std::string_view s);
    const DeviceBuffer& data(bool shared) const noexcept;
    bool complete() const noexcept;
    int device_, experts_, routed_inter_, shared_inter_;
    DeviceBuffer routed_, shared_;
    std::bitset<size_t{3} * (384 + 1)> uploaded_;
};
struct MegaMoeWorkspace {
    MegaMoeWorkspace(std::span<const int> devices, std::span<const cudaStream_t> st, bool draft,
                     ParallelConfig parallel);
    ~MegaMoeWorkspace();
    MegaMoeWorkspace(const MegaMoeWorkspace&) = delete;
    MegaMoeWorkspace& operator=(const MegaMoeWorkspace&) = delete;
    MegaMoeWorkspace(MegaMoeWorkspace&&) = delete;
    MegaMoeWorkspace& operator=(MegaMoeWorkspace&&) = delete;
    size_t bytes() const noexcept;
    void bind(int l, std::span<const MegaMoeWeights* const> w, std::span<const int> devices,
              MegaMoePass pass = MegaMoePass::target) const;
    void forward(int l, std::span<const FfnRank> r, MegaMoePass pass = MegaMoePass::target) const;
    void prepare_capture(int l, int rank, const FfnRank& r,
                         MegaMoePass pass = MegaMoePass::target) const;
    void enqueue_rank_capture(int l, int rank, const FfnRank& r,
                              MegaMoePass pass = MegaMoePass::target,
                              bool prequantized = false) const;
    int round_cap() const noexcept;
    MhcFp8Out fp8_stage(int rank, bool dynamic_rows = true) const noexcept;
    void set_req_rows(int rank, cudaStream_t stream, int rows) const;
    void set_launch_pool(const RankLaunchPool* pool) const noexcept;
    static void reserve_routes(const FfnRank& r);
    class State;
    std::unique_ptr<State> state_;
};
cudaError_t widen_target_scores(const void* in, float* out, int32_t rows, cudaStream_t s);
struct OrdinarySample {
    double uniform;
    int32_t score_offset;
    bool greedy;
};
struct OrdinarySampling {
    const uint16_t* logits;
    const OrdinarySample* inputs;
    int32_t* tokens;
    void* tiles;
    float* weights;
};
size_t ordinary_sampling_tile_bytes(int32_t rows) noexcept;
cudaError_t sample_ordinary(const OrdinarySampling& b, int32_t rows, cudaStream_t s);
struct DraftRandom {
    uint64_t seed = 0, counter = 0;
    double uniform();
};
struct DraftCommit {
    int32_t accepted, next_token;
    int32_t target_rows_to_commit() const noexcept;
};
DraftCommit verify_draft(const std::array<int32_t, draft_block_size>& draft_tokens,
                         std::span<const float> target_rows,
                         const std::array<std::span<const float>, draft_block_size>& dr, int32_t v,
                         bool greedy, DraftRandom& random);
struct DraftDraws {
    double temperature, uniform[draft_block_size];
};
struct DraftMarkovWeights {
    const void *embed, *head;
};
struct DraftSamplingBatch {
    float* logits;
    const int32_t* anchors;
    const DraftDraws* draws;
    int32_t* tokens;
    void* scratch;
    const int32_t* active;
    DraftMarkovWeights weights;
};
struct DraftContext {
    std::array<const void*, 3> taps;
    int32_t lane, first, count;
};
struct DraftContextEntry {
    std::array<const void*, 3> taps;
    int32_t lane, first, count, offset;
};
struct DraftContextBatch {
    DraftContextEntry items[64];
    int32_t lanes, total_rows;
};
DraftContextBatch make_draft_ctx_batch(std::span<const DraftContext> list) noexcept;
struct DraftRequest {
    int32_t lane = 0, anchor = 0, anchor_position = 0;
    double temperature = 0.0;
    DraftRandom random;
    bool device_verify = false;
};
struct DraftTokens {
    std::array<int32_t, draft_block_size> tokens{};
    DraftRandom random;
};
struct DraftVerification {
    int32_t proposal_row, score_offset;
};
struct DraftVerificationResult {
    DraftCommit commit{};
    DraftRandom random;
};
struct VerificationDraws {
    DraftVerification item{};
    double uniform[draft_block_size + 1]{};
    DraftRandom random;
    bool greedy = false;
};
struct VerificationRow {
    double target_mass, proposal_inverse_mass, prefix;
    bool accepted;
    int32_t greedy_token;
};
struct VerificationGeometry {
    float* target_logits;
    int32_t proposal_count, active;
};
struct DeviceVerification {
    float* target_logits{};
    const float* proposal_weights{};
    const int32_t* tokens{};
    const VerificationDraws* items{};
    VerificationRow* rows{};
    DraftVerificationResult* results{};
    int32_t proposal_count{};
    const VerificationGeometry* geometry = nullptr;
};
struct DraftHandoff {
    const int32_t* anchors4{};
    const int32_t* draft_tokens{};
    std::array<void*, max_ranks> dst_tok_hist{};
    size_t hist_off = 0;
    int32_t lanes = 0, padded_rows = 0, num_dsts = 0;
};
cudaError_t draft_sample_bucket(const DraftSamplingBatch& b, int32_t bucket, cudaStream_t s);
cudaError_t draft_context_inputs(const DraftContext& c, void* context, int32_t* pos, int64_t* sl,
                                 cudaStream_t s);
cudaError_t draft_context_inputs_batch(const DraftContextBatch& b, void* context, int32_t* pos,
                                       int64_t* sl, cudaStream_t s);
cudaError_t draft_context_inputs_batch_dev(const DraftContextBatch* b_dev, int32_t bucket,
                                           void* context, int32_t* pos, int64_t* sl,
                                           cudaStream_t s);
cudaError_t draft_verify_device(const DeviceVerification& w, int32_t count, cudaStream_t s);
cudaError_t draft_handoff_tokens(const DraftHandoff& h, cudaStream_t s);
namespace detail {
void fill_draft_rotary_freqs(std::span<float> h) noexcept;
void unpack_draft_proposals(const int32_t* prop_ids, int32_t n, std::span<DraftTokens> result);
void fill_verification_draws(std::span<const DraftVerification> items,
                             std::span<const DraftTokens> result, std::span<const DraftDraws> draws,
                             std::span<const int32_t> fb_rows, VerificationDraws* out);
size_t validate_tp_ctx_rows(std::span<const DraftContext> list);
struct DraftMetaSrc {
    int32_t n;
    std::span<const DraftDraws> dr;
    std::span<const int32_t> an, pos, ho;
    std::span<const QuerySpan> sp;
};
void pack_draft_meta(uint8_t* dst, const DraftMetaLayout& lay, const DraftMetaSrc& src) noexcept;
struct DraftReqOut {
    std::vector<DraftTokens>* result;
    std::vector<DraftDraws>* draws;
    std::vector<int32_t>* anchors;
    std::vector<int32_t>* positions;
    std::vector<int32_t>* head_order;
    std::vector<int32_t>* fb_ids;
    std::vector<int32_t>* fb_rows;
    std::vector<QuerySpan>* spans;
    std::vector<uint8_t>* used;
};
size_t prepare_draft_wave(std::span<const DraftRequest> reqs,
                          std::span<const std::pair<int32_t, int32_t>> ctx, DraftReqOut out);
}
struct DraftPlacement {
    int32_t rank = 0, device = 0, lanes = 0, tp_size = 1;
    const SglangGpuRuntimeV2* gpu = nullptr;
    void* gpu_ctx = nullptr;
    SglangGpuCommGroupV2* group = nullptr;
};
struct DraftPosition {
    int32_t lane = 0, pos = 0;
};
struct DraftModelState;
struct DraftModel {
    DraftModel(const RankWeights& w, DraftPlacement p, cudaStream_t s, FfnWorkspace& ffn);
    void reset(int32_t lane);
    bool ready(DraftPosition target) const;
    void record_context(std::span<const DraftContext> list);
    static void record_context_tp(std::span<DraftModel* const> r,
                                  std::span<const std::span<const DraftContext>> lists,
                                  bool cuda_graphs);
    static cudaGraphExec_t
    prepare_tp_record_context(std::span<DraftModel* const> r,
                              std::span<const std::span<const DraftContext>> lists,
                              bool cuda_graphs);
    static void launch_tp_record_context(std::span<DraftModel* const> r, cudaGraphExec_t exec);
    void set_mnnvl(const SglangGpuMnnvlHandlesV2* ar) noexcept;
    void set_launch_pool(const RankLaunchPool* pool) const noexcept;
    const int32_t* proposal_tokens_device() const noexcept;
    void reserve_workspace();
    void prepare_graphs();
    static void bind_ffn(MegaMoeWorkspace& ws, std::span<DraftModel* const> r);
    static void launch_propose_wave(std::span<DraftModel* const> r,
                                    std::span<const std::span<const DraftRequest>> reqs,
                                    bool graphs = false);
    static std::array<std::vector<DraftTokens>, max_ranks>
    finish_propose_wave(std::span<DraftModel* const> r);
    static std::array<std::vector<DraftTokens>, max_ranks>
    propose_wave(std::span<DraftModel* const> r,
                 std::span<const std::span<const DraftRequest>> reqs, bool graphs = false);
    DraftCommit verify(size_t row, std::span<const float> target_rows, DraftRandom& random) const;
    void launch_verification(float* target_logits, std::span<const DraftVerification> it,
                             bool cuda_graphs = false);
    std::span<const DraftVerificationResult> verification_results() const;
    size_t device_bytes() const noexcept;
    std::shared_ptr<DraftModelState> state_;
};
struct EngramRankBatch {
    const int32_t* ids_history{};
    void* residual{};
    int rows{};
    cudaStream_t stream{};
    const uint16_t* image_mask = nullptr;
};
struct Engram {
    Engram(TokenizerBinding t, std::span<const RankWeights* const> w, std::span<const int> d,
           int max_rows, const SglangGpuCommV2& comm, SglangGpuCommGroupV2* g);
    void prefetch_rank(int layer, const int32_t* hist, int rows, cudaStream_t main_stream,
                       int rank) const;
    void apply_prefetched_rank(int layer, const EngramRankBatch& b, int rank) const;
    bool host_offload() const noexcept;
    void synchronize() const;
    void join_rank(cudaStream_t main_stream, int rank) const;
    void apply_rank_p2p(int l, const EngramRankBatch& b, int rank) const;
    size_t device_bytes() const noexcept;
    struct Storage;
    std::shared_ptr<Storage> storage_;
};
struct EngramHashColumn {
    uint64_t reciprocal;
    uint32_t prime, offset;
};
struct EngramHashLayout {
    uint64_t multipliers[engram_lookbacks];
    EngramHashColumn columns[engram_columns];
    uint32_t shard_end[max_ranks];
    int32_t num_shards;
};
struct alignas(8) EngramPackedRow {
    uint64_t values[engram_row_width / sizeof(uint64_t)], scales;
};
struct EngramOffsets {
    int start[max_ranks];
};
struct EngramRoutes {
    uint32_t *requests, *rows, *counts;
};
struct EngramPeerTables {
    const uint64_t* values[max_ranks];
    const uint64_t* scales[max_ranks];
};
cudaError_t engram_pack_requests(const int32_t* h, const uint32_t* m, EngramHashLayout l, int n,
                                 int r, EngramRoutes rt, cudaStream_t s);
cudaError_t engram_pack_responses(const uint32_t* q, Matrix sh, EngramPackedRow* res, int n,
                                  cudaStream_t s);
cudaError_t engram_unpack(const uint32_t* rt, int st, EngramOffsets off, Matrix sh,
                          const EngramPackedRow* res, void* out, int rows, cudaStream_t s);
cudaError_t engram_gather_p2p(const int32_t* h, const uint32_t* m, EngramHashLayout l,
                              EngramPeerTables peers, void* out, int rows, cudaStream_t s);
cudaError_t engram_gate(void* res, const Matrix& q, const void* pr, const Matrix& k,
                        const uint16_t* imask, int rows, cudaStream_t s);
struct VisionGrid {
    int32_t height, width;
};
struct VisionEncoder {
    explicit VisionEncoder(const RankWeights& w);
    void reserve_workspace();
    void encode(std::span<const float> p, std::span<const VisionGrid> g, void* out, cudaStream_t s);
    size_t device_bytes() const noexcept;
    class State;
    std::shared_ptr<State> state_;
};
namespace vision {
inline constexpr int patch_edge = 14, model_width = 1024, heads = 16, layers = 32, mlp_width = 2816,
                     merge_edge = 3, max_image_rows = 1024;
}
}
