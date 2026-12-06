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
inline constexpr int dep_ranks = 4, hidden_width = 5120, vocabulary = 129280;
inline constexpr int max_positions = 1048576, target_layers = 40, target_mega_sms = 148;
inline constexpr int engram_orders = 3, engram_lookbacks = engram_orders + 1, engram_heads = 8;
inline constexpr int engram_columns = engram_orders * engram_heads, engram_row_width = 256;
inline constexpr int engram_scale_width = engram_row_width / 32;
inline constexpr int engram_input_width = engram_columns * engram_row_width, engram_pad_id = 2;
inline constexpr float rms_epsilon = 1e-20F;
inline constexpr int32_t ordinary_sample_host = -2, draft_block_size = 5, draft_window = 128;
inline constexpr int32_t draft_output_groups = 8, draft_output_reduction = 4096;
inline constexpr int32_t draft_output_width = 8192;
namespace detail {
inline constexpr int32_t draft_layers = 3;
}
inline constexpr size_t tap_width = static_cast<size_t>(detail::draft_layers) * hidden_width;
inline constexpr std::array engram_layers{1, 14};
void check_cuda(cudaError_t result);
void check_cuda(cudaError_t result, std::string_view operation);
void copy_h2d(void* dst, size_t bytes, const void* src, cudaStream_t stream);
void copy_d2d(void* dst, size_t bytes, const void* src, cudaStream_t stream);
void copy_d2h(void* dst, size_t bytes, const void* src, cudaStream_t stream);
void fill_async(void* dst, int value, size_t bytes, cudaStream_t stream);
class DeviceGuard {
  public:
    explicit DeviceGuard(int device);
    ~DeviceGuard();
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
    DeviceGuard(DeviceGuard&&) = delete;
    DeviceGuard& operator=(DeviceGuard&&) = delete;

  private:
    int previous_ = -1;
    bool changed_ = false;
};
struct DevicePool;
class DevicePools {
  public:
    DevicePools(SglangCapabilityV1 execution, std::span<const int> devices, double utilization);
    void commit(size_t bytes, std::span<const cudaStream_t> streams);
    size_t available(size_t rank) const;
    void quarantine() const noexcept;

  private:
    friend class DeviceBuffer;
    const std::shared_ptr<DevicePool>& for_device(int device) const;
    std::vector<std::shared_ptr<DevicePool>> pools_;
};
class DevicePoolScope {
  public:
    explicit DevicePoolScope(const DevicePools& pools) noexcept;
    ~DevicePoolScope();
    DevicePoolScope(const DevicePoolScope&) = delete;
    DevicePoolScope& operator=(const DevicePoolScope&) = delete;
    DevicePoolScope(DevicePoolScope&&) = delete;
    DevicePoolScope& operator=(DevicePoolScope&&) = delete;

  private:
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
class DeviceStream {
  public:
    explicit DeviceStream(int device);
    ~DeviceStream();
    DeviceStream(const DeviceStream&) = delete;
    DeviceStream& operator=(const DeviceStream&) = delete;
    DeviceStream(DeviceStream&&) = delete;
    DeviceStream& operator=(DeviceStream&&) = delete;
    cudaStream_t get() const noexcept;
    void synchronize() const;

  private:
    int device_;
    cudaStream_t stream_ = nullptr;
};
class WeightStorage;
class Checkpoint;
class MegaMoeWeights;
class RankWeights {
  public:
    RankWeights();
    ~RankWeights();
    RankWeights(RankWeights&&) noexcept;
    RankWeights& operator=(RankWeights&&) noexcept;
    RankWeights(const RankWeights&) = delete;
    RankWeights& operator=(const RankWeights&) = delete;
    const Matrix& at(std::string_view name) const;
    const MegaMoeWeights* packed_ffn(std::string_view layer) const noexcept;
    size_t bytes() const noexcept;
    int device() const noexcept;

  private:
    friend class Checkpoint;
    std::map<std::string, Matrix, std::less<>> tensors_;
    std::unique_ptr<WeightStorage> storage_;
};
class Checkpoint {
  public:
    Checkpoint(const std::filesystem::path& directory, const std::array<int, dep_ranks>& devices,
               bool load_draft, SglangCapabilityV1 execution, double utilization);
    static RankWeights load_vision(const std::filesystem::path& directory, int device,
                                   SglangCapabilityV1 execution, double utilization);
    const RankWeights& rank(size_t rank) const;
    const std::string& identity() const noexcept;

  private:
    Checkpoint(const std::filesystem::path& directory, const std::array<int, dep_ranks>& devices,
               bool load_draft, bool vision_only, SglangCapabilityV1 execution, double utilization);
    std::array<RankWeights, dep_ranks> ranks_;
    std::string identity_;
};
class DecodeGraph {
  public:
    DecodeGraph(int device, cudaStream_t stream);
    ~DecodeGraph();
    DecodeGraph(const DecodeGraph&) = delete;
    DecodeGraph& operator=(const DecodeGraph&) = delete;
    DecodeGraph(DecodeGraph&&) = delete;
    DecodeGraph& operator=(DecodeGraph&&) = delete;
    bool capture(const std::function<void()>& enqueue);
    void launch() const;

  private:
    int device_;
    cudaStream_t stream_;
    cudaGraphExec_t exec_ = nullptr;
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
class TargetMhcPrenorm {
  public:
    explicit TargetMhcPrenorm(int device);
    void reserve(int rows);
    static void shifted(const MhcWeights& weights, const MhcPrenormBatch& batch);
    static bool shifted_post(const MhcWeights& weights, const MhcPrenormBatch& batch,
                             const void* branch, void* post);
    static size_t device_bytes() noexcept;

  private:
    int device_;
};
struct FfnWeights {
    Matrix router{};
    const float* bias{};
    const float* image_bias{};
    int local_experts{};
    int top_k{};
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
struct MegaGateInput {
    const void *activations, *weight;
    const float *bias, *image_bias;
    const uint16_t* image_mask;
    int rows, experts, device;
    cudaStream_t stream;
};
struct MegaGateOutput {
    int32_t* ids;
    float* weights;
};
size_t target_mega_gate_scratch_bytes(int max_rows);
void launch_mega_gate(const MegaGateInput& input, MegaGateOutput output, DeviceBuffer& scores);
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
cudaError_t widen_target_scores(const void* input, float* output, int32_t rows,
                                cudaStream_t stream);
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
class Sampler;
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
                         int32_t vocabulary_size, bool greedy, DraftRandom& random);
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
class DraftGraphSwitch {
  public:
    DraftGraphSwitch(int device, cudaStream_t stream);
    ~DraftGraphSwitch();
    DraftGraphSwitch(const DraftGraphSwitch&) = delete;
    DraftGraphSwitch& operator=(const DraftGraphSwitch&) = delete;
    DraftGraphSwitch(DraftGraphSwitch&&) = delete;
    DraftGraphSwitch& operator=(DraftGraphSwitch&&) = delete;
    bool capture(const int32_t* active, int32_t first, int32_t last,
                 const std::function<void(int32_t)>& enqueue);
    void launch() const;

  private:
    int device_;
    cudaStream_t stream_;
    cudaGraphExec_t exec_ = nullptr;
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
cudaError_t draft_markov(float* logits, const int32_t* previous, DraftMarkovWeights weights,
                         int32_t rows, cudaStream_t stream);
cudaError_t draft_sample(float* logits, int32_t rows, const DraftDraws* draws, int32_t* tokens,
                         void* scratch, int32_t step, cudaStream_t stream);
cudaError_t draft_sample_bucket(const DraftSamplingBatch& batch, int32_t bucket,
                                cudaStream_t stream);
cudaError_t draft_context_inputs(const void* tap0, const void* tap1, const void* tap2,
                                 void* context, int32_t* positions, int64_t* slots, int32_t lane,
                                 int32_t first, int32_t rows, cudaStream_t stream);
cudaError_t draft_verify_device(const DeviceVerification& wave, int32_t count, cudaStream_t stream);
struct DraftPlacement {
    int32_t rank = 0;
    int32_t device = 0;
    int32_t lanes = 0;
};
struct DraftPosition {
    int32_t lane = 0;
    int32_t pos = 0;
};
struct DraftModelState;
class DraftModel {
  public:
    DraftModel(const RankWeights& weights, DraftPlacement placement, cudaStream_t stream,
               FfnWorkspace& ffn);
    ~DraftModel();
    DraftModel(const DraftModel&) = delete;
    DraftModel& operator=(const DraftModel&) = delete;
    DraftModel(DraftModel&&) = delete;
    DraftModel& operator=(DraftModel&&) = delete;
    void reset(int32_t lane);
    bool ready(DraftPosition target) const;
    void record_context(std::span<const DraftContext> list);
    void reserve_workspace();
    size_t window_bytes() const noexcept;
    void prepare_graphs();
    static void bind_ffn(MegaMoeWorkspace& ws, const std::array<DraftModel*, dep_ranks>& ranks);
    static std::array<std::vector<DraftTokens>, dep_ranks>
    propose_wave(const SglangDepV1& dep, SglangDepGroupV1* group,
                 const std::array<DraftModel*, dep_ranks>& ranks,
                 const std::array<std::span<const DraftRequest>, dep_ranks>& reqs,
                 bool cuda_graphs = false);
    DraftCommit verify(size_t proposal_row, std::span<const float> target_rows,
                       DraftRandom& random) const;
    void launch_verification(float* target_logits, std::span<const DraftVerification> items,
                             bool cuda_graphs = false);
    std::span<const DraftVerificationResult> verification_results() const;
    size_t device_bytes() const noexcept;

  private:
    std::unique_ptr<DraftModelState> state_;
};
struct EngramRankBatch {
    const int32_t* ids_history{};
    void* residual{};
    int rows{};
    cudaStream_t stream{};
    const uint16_t* image_mask = nullptr;
};
class Engram {
  public:
    Engram(const Tokenizer& tokenizer,
           const std::array<const RankWeights*, SGLANG_DEP_RANKS>& weights,
           const std::array<int, SGLANG_DEP_RANKS>& devices, int max_rows, const SglangDepV1& dep,
           SglangDepGroupV1* group);
    ~Engram();
    Engram(const Engram&) = delete;
    Engram& operator=(const Engram&) = delete;
    Engram(Engram&&) = delete;
    Engram& operator=(Engram&&) = delete;
    void apply(int layer, const std::array<EngramRankBatch, SGLANG_DEP_RANKS>& batches);
    size_t device_bytes() const noexcept;

  private:
    struct Storage;
    std::unique_ptr<Storage> storage_;
};
struct EngramHashColumn {
    uint64_t reciprocal;
    uint32_t prime, offset;
};
struct EngramHashLayout {
    uint64_t multipliers[engram_lookbacks];
    EngramHashColumn columns[engram_columns];
    uint32_t shard_end[SGLANG_DEP_RANKS];
};
std::vector<uint32_t> engram_token_map(const Tokenizer& tokenizer);
std::array<EngramHashLayout, engram_layers.size()> engram_hash_layouts();
struct alignas(8) EngramPackedRow {
    uint64_t values[engram_row_width / sizeof(uint64_t)], scales;
};
struct EngramOffsets {
    int start[SGLANG_DEP_RANKS];
};
struct EngramRoutes {
    uint32_t *requests, *rows, *counts;
};
cudaError_t engram_pack_requests(const int32_t* history, const uint32_t* token_map,
                                 EngramHashLayout layout, int rows, int rank, EngramRoutes routes,
                                 cudaStream_t stream);
cudaError_t engram_pack_responses(const uint32_t* requests, Matrix shard, EngramPackedRow* results,
                                  int count, cudaStream_t stream);
cudaError_t engram_unpack(const uint32_t* routes, int stride, EngramOffsets offsets, Matrix shard,
                          const EngramPackedRow* result, void* output, int rows,
                          cudaStream_t stream);
cudaError_t engram_gate(void* residual, const Matrix& q_weight, const void* projection,
                        const Matrix& k_weight, const uint16_t* image_mask, int rows,
                        cudaStream_t stream);
struct VisionGrid {
    int32_t height, width;
};
size_t vision_output_rows(std::span<const VisionGrid> grids);
class VisionEncoder {
  public:
    explicit VisionEncoder(const RankWeights& weights);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;
    VisionEncoder(VisionEncoder&&) = delete;
    VisionEncoder& operator=(VisionEncoder&&) = delete;
    void reserve_workspace();
    void encode(std::span<const float> normalized_patches, std::span<const VisionGrid> grids,
                void* device_output, cudaStream_t stream);
    size_t device_bytes() const noexcept;

  private:
    class State;
    std::unique_ptr<State> state_;
};
namespace vision {
using Bf16 = __nv_bfloat16;
inline constexpr int patch_edge = 14, patch_width = 3 * patch_edge * patch_edge, model_width = 1024;
inline constexpr int head_width = 64, heads = model_width / head_width, layers = 32;
inline constexpr int mlp_width = 2816, merge_edge = 3;
inline constexpr int merge_width = model_width * merge_edge * merge_edge;
inline constexpr int max_image_rows = 1024, rope_theta = 10000;
struct Projection {
    Matrix weight{};
    const Bf16* bias = nullptr;
};
struct Boundaries {
    const Bf16 *start, *newline, *end;
};
void project(const Bf16* input, const Projection& projection, Bf16* out, int rows,
             cudaStream_t stream);
void convert(const float* input, Bf16* out, int rows, cudaStream_t stream);
void rms(const Bf16* input, const Bf16* weight, Bf16* out, int rows, cudaStream_t stream);
void rope_coefficients(float2* coefficients, VisionGrid grid, cudaStream_t stream);
void rotate(Bf16* qkv, const float2* coefficients, int rows, cudaStream_t stream);
void attend(const Bf16* qkv, Bf16* out, int rows, cudaStream_t stream);
void add(Bf16* residual, const Bf16* branch, int rows, cudaStream_t stream);
void gate(const Bf16* gate_up, Bf16* out, int rows, cudaStream_t stream);
void merge(const Bf16* input, Bf16* out, VisionGrid grid, VisionGrid merged_grid,
           cudaStream_t stream);
void gelu(Bf16* input, int rows, cudaStream_t stream);
void pack(const Bf16* input, const Boundaries& boundaries, Bf16* out, VisionGrid merged_grid,
          cudaStream_t stream);
}
}
}
