#pragma once
#include "sglang/execution/cuda_api.h"
#include "sglang/ops/deepseek_v41.h"
#include "sglang/parallel/dep_api.h"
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
namespace sglang {
class Tokenizer;
namespace deepseek_v41 {
inline constexpr int dep_ranks = 4, hidden_width = 5120, vocabulary = 129280,
                     max_positions = 1048576, target_layers = 40, target_mega_sms = 148,
                     engram_lookbacks = 4, engram_heads = 8, engram_columns = 24,
                     engram_row_width = 256, engram_scale_width = 8;
inline constexpr float rms_epsilon = 1e-20F;
inline constexpr int32_t ordinary_sample_host = -2, draft_block_size = 5, draft_window = 128,
                         draft_output_groups = 8, draft_output_reduction = 4096,
                         draft_output_width = 8192;
namespace detail {
inline constexpr int32_t draft_layers = 3;
}
inline constexpr std::array engram_layers{1, 14};
void check_cuda(cudaError_t result);
void check_cuda(cudaError_t result, std::string_view operation);
void copy_h2d(void* dst, size_t bytes, const void* src, cudaStream_t stream);
void copy_d2d(void* dst, size_t bytes, const void* src, cudaStream_t stream);
void copy_d2h(void* dst, size_t bytes, const void* src, cudaStream_t stream);
void fill_async(void* dst, int value, size_t bytes, cudaStream_t stream);
struct DeviceGuard {
    explicit DeviceGuard(int device);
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
    DevicePools(SglangCapabilityV1 execution, std::span<const int> devices, double utilization);
    void commit(size_t bytes, std::span<const cudaStream_t> streams);
    size_t available(size_t rank) const;
    void quarantine() const noexcept;
    const std::shared_ptr<DevicePool>& for_device(int device) const;
    std::vector<std::shared_ptr<DevicePool>> pools_;
};
struct DevicePoolScope {
    explicit DevicePoolScope(const DevicePools& pools) noexcept;
    ~DevicePoolScope();
    DevicePoolScope(const DevicePoolScope&) = delete;
    DevicePoolScope& operator=(const DevicePoolScope&) = delete;
    DevicePoolScope(DevicePoolScope&&) = delete;
    DevicePoolScope& operator=(DevicePoolScope&&) = delete;
    const DevicePools* previous_;
};
size_t workspace_backing_bytes(size_t bytes) noexcept;
class DeviceBuffer {
  public:
    DeviceBuffer();
    DeviceBuffer(int device, size_t bytes);
    ~DeviceBuffer();
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void* data() const noexcept;
    uint8_t* bytes() const noexcept;
    size_t size() const noexcept;
    void reserve(int device, size_t bytes);

  private:
    void release() noexcept;
    void* data_ = nullptr;
    size_t size_ = 0;
    std::shared_ptr<DevicePool> pool_;
};
struct DeviceStream {
    explicit DeviceStream(int device);
    cudaStream_t get() const noexcept;
    void synchronize() const;
    int device_;
    std::shared_ptr<CUstream_st> stream_;
};
class WeightStorage;
class MegaMoeWeights;
struct RankWeights {
    const Matrix& at(std::string_view name) const;
    const MegaMoeWeights* packed_ffn(std::string_view layer) const noexcept;
    size_t bytes() const noexcept;
    int device() const noexcept;
    std::map<std::string, Matrix, std::less<>> tensors_;
    std::shared_ptr<WeightStorage> storage_;
};
struct Checkpoint {
    Checkpoint(const std::filesystem::path& directory, const std::array<int, dep_ranks>& devices,
               bool load_draft, SglangCapabilityV1 execution, double utilization);
    const RankWeights& rank(size_t rank) const;
    const std::string& identity() const noexcept;
    std::array<RankWeights, dep_ranks> ranks_;
    std::string identity_;
};
struct DecodeGraph {
    DecodeGraph(int device, cudaStream_t stream);
    bool capture(const std::function<void()>& enqueue);
    bool capture_switch(const int32_t* active, int32_t first, int32_t last,
                        const std::function<void(int32_t)>& enqueue);
    void launch() const;
    int device_;
    cudaStream_t stream_;
    std::shared_ptr<CUgraphExec_st> exec_;
};
struct DecodeBucket {
    int32_t rows = 0;
    bool retained_decode = false;
    std::array<std::unique_ptr<DecodeGraph>, target_layers + 1> segments;
    std::array<std::unique_ptr<DecodeGraph>, target_layers> retained;
    uint32_t capture(int device, cudaStream_t stream, int32_t first_global_layer,
                     const std::function<void(int32_t, bool)>& enqueue);
};
enum class MhcBranch { attention, ffn };
struct MhcWeights {
    const float *projection, *scale, *base;
    const void* norm;
};
MhcWeights load_mhc(const RankWeights& weights, std::string_view layer_prefix, MhcBranch branch);
void begin_mhc(const MhcWeights& weights, const void* residual, const float* previous,
               float* current, void* input, int rows, cudaStream_t stream,
               MhcPrecision precision = MhcPrecision::fp32);
void finish_mhc(const void* output, void* residual, const float* current, int rows,
                cudaStream_t stream);
struct MhcPrenormBatch {
    const void* residual;
    const float* previous;
    float* current;
    void* input;
    int rows;
    cudaStream_t stream;
};
void mhc_shifted(const MhcWeights& weights, const MhcPrenormBatch& batch);
bool mhc_shifted_post(const MhcWeights& weights, const MhcPrenormBatch& batch, const void* branch,
                      void* post);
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
};
struct FfnRoutes {
    int32_t* ids;
    float* weights;
};
void launch_ffn_gate(const FfnRank& rank, FfnRoutes routes);
void reserve_ffn_gate(const FfnRank& rank);
FfnWeights load_ffn(const RankWeights& weights, std::string_view layer_prefix, int rank);
void enable_mega_moe_peers(const std::array<int, dep_ranks>& devices);
enum class ExpertProjection { gate, up, down };
enum class MegaMoePass { target, draft };
class MegaMoeWeights {
  public:
    MegaMoeWeights(int device, int local_experts);
    size_t bytes() const noexcept;
    int experts() const noexcept;
    void upload(DeviceBuffer& staging, int expert, ExpertProjection projection,
                std::string_view values, std::string_view scales);
    const DeviceBuffer& data(bool shared) const noexcept;
    bool complete() const noexcept;

  private:
    int device_, experts_;
    DeviceBuffer routed_, shared_;
    std::bitset<size_t{3} * ((384 / dep_ranks) + 1)> uploaded_;
};
class MegaMoeWorkspace {
  public:
    MegaMoeWorkspace(const std::array<int, dep_ranks>& devices,
                     const std::array<cudaStream_t, dep_ranks>& streams, bool use_draft);
    ~MegaMoeWorkspace();
    MegaMoeWorkspace(const MegaMoeWorkspace&) = delete;
    MegaMoeWorkspace& operator=(const MegaMoeWorkspace&) = delete;
    MegaMoeWorkspace(MegaMoeWorkspace&&) = delete;
    MegaMoeWorkspace& operator=(MegaMoeWorkspace&&) = delete;
    size_t bytes() const noexcept;
    void bind(int layer, const std::array<const MegaMoeWeights*, dep_ranks>& weights,
              const std::array<int, dep_ranks>& devices, MegaMoePass pass = MegaMoePass::target);
    void forward(int layer, const std::array<FfnRank, dep_ranks>& ranks,
                 MegaMoePass pass = MegaMoePass::target) const;
    static void reserve_routes(const FfnRank& rank);

  private:
    class State;
    std::unique_ptr<State> state_;
};
cudaError_t widen_target_scores(const void* in, float* out, int32_t rows, cudaStream_t stream);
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
cudaError_t sample_ordinary(const OrdinarySampling& batch, int32_t rows, cudaStream_t stream);
struct Request;
struct Sampler;
int32_t finish_ordinary_sample(Sampler& sampler, Request& request, const OrdinarySample& sample,
                               int32_t token, std::span<const float> fallback_logits);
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
                         const std::array<std::span<const float>, draft_block_size>& draft_rows,
                         int32_t vocab, bool greedy, DraftRandom& random);
struct DraftDraws {
    double temperature;
    double uniform[draft_block_size];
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
};
struct VerificationRow {
    double target_mass, proposal_inverse_mass, prefix;
    bool accepted;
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
cudaError_t draft_sample_bucket(const DraftSamplingBatch& batch, int32_t bucket, cudaStream_t s);
cudaError_t draft_context_inputs(const DraftContext& ctx, void* context, int32_t* positions,
                                 int64_t* slots, cudaStream_t s);
cudaError_t draft_verify_device(const DeviceVerification& wave, int32_t count, cudaStream_t s);
struct DraftPlacement {
    int32_t rank = 0, device = 0, lanes = 0;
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
    void reserve_workspace();
    void prepare_graphs();
    static void bind_ffn(MegaMoeWorkspace& ws, const std::array<DraftModel*, dep_ranks>& ranks);
    static std::array<std::vector<DraftTokens>, dep_ranks>
    propose_wave(const std::array<DraftModel*, dep_ranks>& ranks,
                 const std::array<std::span<const DraftRequest>, dep_ranks>& reqs,
                 bool cuda_graphs = false);
    DraftCommit verify(size_t row, std::span<const float> target_rows, DraftRandom& random) const;
    void launch_verification(float* target_logits, std::span<const DraftVerification> items,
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
    Engram(const Tokenizer& tokenizer, const std::array<const RankWeights*, dep_ranks>& weights,
           const std::array<int, dep_ranks>& devices, int max_rows, const SglangDepV1& dep,
           SglangDepGroupV1* group);
    void apply(int layer, const std::array<EngramRankBatch, dep_ranks>& batches);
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
    uint32_t shard_end[dep_ranks];
};
struct alignas(8) EngramPackedRow {
    uint64_t values[engram_row_width / sizeof(uint64_t)], scales;
};
struct EngramOffsets {
    int start[dep_ranks];
};
struct EngramRoutes {
    uint32_t *requests, *rows, *counts;
};
cudaError_t engram_pack_requests(const int32_t* history, const uint32_t* token_map,
                                 EngramHashLayout layout, int rows, int rank, EngramRoutes routes,
                                 cudaStream_t stream);
cudaError_t engram_pack_responses(const uint32_t* requests, Matrix shard, EngramPackedRow* res,
                                  int count, cudaStream_t stream);
cudaError_t engram_unpack(const uint32_t* routes, int stride, EngramOffsets offsets, Matrix shard,
                          const EngramPackedRow* res, void* out, int rows, cudaStream_t stream);
cudaError_t engram_gate(void* residual, const Matrix& q, const void* proj, const Matrix& k,
                        const uint16_t* mask, int rows, cudaStream_t stream);
struct VisionGrid {
    int32_t height, width;
};
struct VisionEncoder {
    explicit VisionEncoder(const RankWeights& weights);
    void reserve_workspace();
    void encode(std::span<const float> patches, std::span<const VisionGrid> grids, void* output,
                cudaStream_t stream);
    size_t device_bytes() const noexcept;
    class State;
    std::shared_ptr<State> state_;
};
namespace vision {
using Bf16 = __nv_bfloat16;
inline constexpr int patch_edge = 14, patch_width = 3 * patch_edge * patch_edge, model_width = 1024,
                     head_width = 64, heads = model_width / head_width, layers = 32,
                     mlp_width = 2816, merge_edge = 3,
                     merge_width = model_width * merge_edge * merge_edge, max_image_rows = 1024,
                     rope_theta = 10000;
struct Projection {
    Matrix weight{};
    const Bf16* bias = nullptr;
};
struct Boundaries {
    const Bf16 *start, *newline, *end;
};
void project(const Bf16* in, const Projection& p, Bf16* out, int rows, cudaStream_t s);
void convert(const float* in, Bf16* out, int rows, cudaStream_t s);
void rms(const Bf16* in, const Bf16* w, Bf16* out, int rows, cudaStream_t s);
void rope_coefficients(float2* coeffs, VisionGrid grid, cudaStream_t s);
void rotate(Bf16* qkv, const float2* coeffs, int rows, cudaStream_t s);
void attend(const Bf16* qkv, Bf16* out, int rows, cudaStream_t s);
void add(Bf16* residual, const Bf16* branch, int rows, cudaStream_t s);
void gate(const Bf16* gu, Bf16* out, int rows, cudaStream_t s);
void merge(const Bf16* in, Bf16* out, VisionGrid grid, VisionGrid mg, cudaStream_t s);
void gelu(Bf16* in, int rows, cudaStream_t s);
void pack(const Bf16* in, const Boundaries& b, Bf16* out, VisionGrid mg, cudaStream_t s);
}
}
}
