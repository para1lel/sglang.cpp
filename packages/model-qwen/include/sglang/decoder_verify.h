#pragma once

#include "sglang/decoder_batch.h"
#include "sglang/decoder_internal.h"
#include "sglang/text/gdn_local.h"
#include "sglang/text/gqa/gqa_decode_long.cuh"
#include "sglang/text/row_copy.h"
#include "sglang/text/target_fp8.h"

#include <initializer_list>

namespace sglang::decoder {

struct VerificationCopyRows {
    static constexpr int capacity = row_copy_capacity;
    void* destination[capacity];
};

struct VerificationEmbeddingTokens {
    int id[VerificationCopyRows::capacity];
};

cudaError_t gather_verification_embeddings(const __nv_bfloat16* w, int vocab,
                                           const VerificationEmbeddingTokens& tok,
                                           const VerificationCopyRows& out, int n, cudaStream_t s);
cudaError_t gather_verification_embeddings(const __nv_bfloat16* w, const int* dev_tok,
                                           const VerificationCopyRows& out, int n, cudaStream_t s);
cudaError_t scatter_verification_hidden(const __nv_bfloat16* src, const VerificationCopyRows& out,
                                        int n, cudaStream_t s);

struct DraftDepthScratch;
struct MtpDraftInput;
struct VerificationGraphBinding;
struct VerificationWorkspace;

inline constexpr int target_verify_max_rows = decoder_max_mtp_steps + 1;
static_assert(target_verify_max_rows <= text_fp8_max_batch);
static_assert(target_verify_max_rows <= text_gdn_max_verify_rows);

enum class VerificationAttention { direct, split, long_context, short_split };

struct VerificationRow {
    Request* request = nullptr;
    Workspace* work = nullptr;
    int position = 0;
    TargetVerification* verification = nullptr;
    bool first = false;
    static constexpr auto mode = TextGdnMode::decode;
    const VerificationGraphBinding* binding = nullptr;
    VerificationAttention graph_attention = VerificationAttention::direct;
    bool constrained = false;
    int rotary_position = -1;
    int binding_lane = 0;
    int binding_row = 0;
    int binding_index = 0;
    gqa_decode::SplitVariant graph_split = gqa_decode::SplitVariant::multi_stage;
    int graph_long_group = 0;
    gqa_decode::LongDecodeShape graph_long_shape{};
};

struct VerificationSequence {
    TargetVerification* verification = nullptr;
    int position = 0;
    const int* tokens = nullptr;
    int count = 0;
    bool constrained = false;
    int rotary_delta = 0;
    bool exact_head = false;
};

static_assert(wide_mtp_lanes == 2 * decoder_batch_max_mtp_lanes);
inline constexpr int verification_packet_rows =
    decoder_batch_max_mtp_lanes * target_verify_max_rows;
inline constexpr int wide_mtp_rows = 2 * verification_packet_rows;
inline constexpr int max_wide_mtp_rows = max_wide_mtp_lanes * target_verify_max_rows;

struct VerificationWorkspace {
    VerificationWorkspace(Allocations& memory, int rows, bool rank_local = false,
                          const VerificationWorkspace* shared_head = nullptr);

    TextGdnReplayRows gdn{};
    std::vector<Workspace> work;
    Bf16* observable;
    Bf16* bf16_head_packed = nullptr;
    Bf16* bf16_head_packed_logits = nullptr;
    TextLogitCandidate* winners;
};

struct VerificationGraphBinding {
    int tokens[max_wide_mtp_rows]{};
    ExactGqaWorkspace scores[max_wide_mtp_rows]{};
    int rotary[max_wide_mtp_rows]{};
    gdn_replay_ssm::Lane gdn[gdn_layers][max_wide_mtp_lanes];
    PagedDecodeLane reads[full_attention_layers][max_wide_mtp_rows];
    gqa_decode::LongGraphBinding history[max_wide_mtp_lanes][full_attention_layers];
};

template <>
VerificationGraphBinding* Allocations::allocate<VerificationGraphBinding>(std::size_t count);

struct VerificationGraph {
    struct Impl;
    explicit VerificationGraph(Allocations& owner);
    ~VerificationGraph();
    VerificationGraph(const VerificationGraph&) = delete;
    VerificationGraph& operator=(const VerificationGraph&) = delete;
    VerificationGraph(VerificationGraph&&) = delete;
    VerificationGraph& operator=(VerificationGraph&&) = delete;
    bool replay(const DecoderModel& model, const VerificationSequence* seqs, int count,
                VerificationRow* rows, int total, bool packed, cudaStream_t stream) const;

    std::unique_ptr<Impl> impl;
};

struct MtpConstraintRound {
    MtpConstraintRound(Request& req, const TokenConstraint& c, int count);

    void begin(const ConstraintCursor& committed, int remaining);
    bool advance(int token);
    void prepare(int row);

    const TokenConstraint* constraint;
    ConstraintCursor cursor;
    std::byte* staging;
    std::size_t stride;
    int remaining = 0;
    int prepared_rows = 0;
    std::array<ConstraintCandidates, target_verify_max_rows> rows{};
};

struct MtpRound {
    MtpDraftRequest* draft = nullptr;
    TargetVerification* target = nullptr;
    Request* request = nullptr;
    MtpConstraintRound* constraint = nullptr;
    const SamplingParameters* sampling = nullptr;
    std::array<int, target_verify_max_rows> tokens{};
    int position = 0;
    int first_output = 0;
    int remaining = 0;
    int proposal_limit = 0;
    const Bf16* draft_hidden = nullptr;
    int drafted = 0;
    int consumed = 0;
    const MediaPrefill* media = nullptr;
    const DecoderOptions* minimum_options = nullptr;
    const AdjustedLogitsWorkspace* adjustment = nullptr;

    using Emit = std::function<bool(int, const Bf16*, bool, int)>;
    using Cancel = std::function<bool()>;

    MtpDraftInput draft_input(int row_position, int token, const Bf16* hidden) const;
    int rows() const;
    int winner(int row) const;
    static bool propose_packets(MtpRound* rounds, int count, const ConstraintWorkspace& scratch,
                                cudaStream_t stream, const Cancel& cancel);
    static void propose_depth(MtpRound* rounds, int count, const DraftDepthScratch& scratch,
                              cudaStream_t stream);
    int text_stop_after(const DecoderOptions& options, const RequestProgress& progress) const;
    bool commit(const Emit& emit, cudaStream_t stream, const Cancel& cancel, MtpDraftInput* repair);
};

struct TargetVerification {
    TargetVerification(Request& req, int cap, int prefix, int rows, cudaStream_t s = nullptr,
                       std::shared_ptr<TextLogitCandidate> winners = nullptr,
                       int gen_top_logprobs = -1, bool rank_local_gdn = false);

    void begin(int position, int count, cudaStream_t stream);
    VerificationRow row(int index);
    const Workspace* checkpoint_row(int index);
    bool graph_eligible(const VerificationSequence& sequence, bool split_attention) const;
    gdn_replay_ssm::Lane gdn_lane(int layer);
    void constrain(const MtpConstraintRound& constraint, const ConstraintWorkspace& scratch,
                   const SamplingParameters* sampling, int first_output,
                   void* sampling_scratch) const;
    void enqueue_generated_logprobs(int row, void* scratch, const float* adjusted) const;
    static void read_all(TargetVerification* const* verifiers, int count, cudaStream_t stream);
    void commit(int count);

    int winner(int index, bool sampled = false, bool constrained = false) const;
    std::shared_ptr<const DecoderTokenLogprobs> generated_logprobs(int index) const;

    std::reference_wrapper<Request> request;
    cudaStream_t stream;
    int capacity;
    int valid_prefix;
    int pending_rows = 0;
    bool ready = false;
    std::optional<VerificationWorkspace> eager_workspace;
    VerificationWorkspace* active_workspace = nullptr;
    TextLogitCandidate* host_winners;
    GeneratedLogprobReadback* host_generated_logprobs = nullptr;
    int generated_top_logprobs;
    bool rank_local_gdn = false;
};

void free_pinned_verifier(void* results);
std::shared_ptr<TextLogitCandidate> prepare_verification_winners(int slots);

PagedDecodeBuffers paged_gqa_buffers(const Workspace& work);
bool short_split_verify_position(const VerificationRow& row);

struct GqaVerifyRowsRange {
    int count;
    int cache_index;
};

using GqaVerifySelection = std::array<bool, max_wide_mtp_rows>;

struct GqaVerifyRemainder {
    const void* context;
    void (*attend)(const void*, const GqaVerifySelection&);
};

bool try_gqa_verify_batch(const GqaLayer& layer, const VerificationRow* rows,
                          GqaVerifyRowsRange range, cudaStream_t stream, bool short_split = false);
bool try_gqa_verify_short(const GqaLayer& layer, const VerificationRow* rows,
                          GqaVerifyRowsRange range, cudaStream_t stream, bool share_kv = false);
int plan_gqa_verify_long(const VerificationRow* rows, GqaVerifyRowsRange range,
                         gqa_decode::LongBatch& read, GqaVerifySelection& sel);
bool try_gqa_verify_long(const GqaLayer& layer, const VerificationRow* rows, int count, int ci,
                         cudaStream_t stream, GqaVerifyRemainder remainder);

class TensorParallel;

namespace tp_verify_graph {

inline constexpr int max_lanes = 2 * wide_mtp_lanes;
inline constexpr int max_rows = max_lanes * target_verify_max_rows;
inline constexpr int short_capacity = target_split_first_position;

int packet_rows(const VerificationRow* rows, int remaining);

struct SplitGroup {
    int first;
    int count;
    gqa_decode::SplitVariant variant;
    bool operator==(const SplitGroup& other) const;
};

struct GqaBinding {
    PagedDecodeLane reads[max_rows];
    gqa_decode::LongGraphBinding long_reads[max_lanes];
};

class Graph;

struct Submission {
    Submission(TensorParallel& transport, Graph* graph) noexcept;
    ~Submission();
    Submission(const Submission&) = delete;
    Submission& operator=(const Submission&) = delete;
    Submission(Submission&&) = delete;
    Submission& operator=(Submission&&) = delete;

  private:
    TensorParallel& group;
    Graph* owner;
    int uncaught;
};

bool owns_collective(const cudaStream_t streams[], int rows);
void record_collective(cudaStream_t stream, bool two_shot = false);
bool run_gdn(cudaStream_t stream, int layer, TextGdnWeights weights);
bool close(std::shared_ptr<Graph>& owner, TensorParallel& group,
           bool device_fenced = false) noexcept;

struct DeviceBinding {
    int tokens[decoder_batch_max_lanes]{};
    RowCopyPair resident[max_rows]{};
    RowCopyPair request[max_rows]{};
    BatchDecodeBinding decode[decoder_batch_max_lanes];
    int rotary[max_rows]{};
    GqaBinding gqa[full_attention_layers];
    gdn_replay_ssm::Lane gdn[gdn_layers][max_lanes];
};

bool short_split_readable(const DeviceBinding& staging, const std::array<int, max_rows>& rows,
                          int count);

struct HostBinding {
    cudaStream_t stream = nullptr;
    DeviceBinding* device = nullptr;
    int rows = 0;
    int lanes = 0;
    int depth = 0;
    std::array<int, max_rows> short_rows{};
    int short_count = 0;
    std::array<int, max_rows> split_rows{};
    std::array<SplitGroup, max_rows / verification_packet_rows> splits{};
    int split_groups = 0;
    int long_count = 0;
    gqa_decode::LongDecodeShape long_shape{};
    std::uint32_t decode_split = 0;
    int gqa_calls = 0;
    int gdn_calls = 0;
    int collectives = 0;
    int two_shot = 0;
    std::array<int, max_rows> short_split_rows{};
    int short_split_count = 0;
};

HostBinding* binding(cudaStream_t stream);
cudaError_t read(const GqaBinding* live, const std::array<int, max_rows>& indices, int rows,
                 int query_heads, cudaStream_t stream);
}

template <>
tp_verify_graph::DeviceBinding*
Allocations::allocate<tp_verify_graph::DeviceBinding>(std::size_t count);

namespace forward_detail {

void project(Bf16Weight weight, const Bf16* input, Bf16* output, cudaStream_t stream);

struct LayerProjection {
    Fp8Weight weight;
    decltype(&Workspace::hidden) output = nullptr;
};

template <typename Lane> Workspace& workspace(const Lane& lane);
Workspace& workspace(const VerificationRow& row);
Workspace& workspace(const BatchGraphLane& lane);

void embed_forward_lanes(const Bf16* embedding, const ForwardLane* lanes, int count,
                         cudaStream_t stream, const char* operation);

static_assert(wide_mtp_rows == text_target_fp8_m40_rows);
static_assert(2 * wide_mtp_rows == text_target_fp8_m80_rows);
static_assert(max_wide_mtp_rows == text_target_fp8_m160_rows);

template <typename Lane> struct LayerBatch {
    const Lane* lanes;
    int count = 0;
    cudaStream_t stream = nullptr;
    std::uint8_t* packed_activation = nullptr;
    Bf16* const* attention_output = nullptr;
    Bf16* const* hidden_output = nullptr;
    bool tensor_parallel = false;
    bool singleton_verify_activation = false;
    const TextFp8Activation* projection_override = nullptr;

    GqaGeometry gqa_geometry() const;
    bool single_decode() const;
    int projection_rows(int group) const;
    void normalize(const Bf16* weight, const char* operation,
                   Bf16* Workspace::* branch = nullptr) const;
    void quantize(Bf16* Workspace::* src, int width) const;
    void project(Fp8Weight weight, Bf16* Workspace::* output) const;
    void project_group(std::initializer_list<LayerProjection> ls) const;
};

template <typename Lane> void run_gdn(const GdnLayer& layer, const LayerBatch<Lane>& batch, int si);
template <typename Lane> void run_gqa(const GqaLayer& layer, const LayerBatch<Lane>& batch, int ci);
}
}
