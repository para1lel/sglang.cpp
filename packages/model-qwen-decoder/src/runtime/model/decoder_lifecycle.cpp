#include "sglang/decoder_internal.h"
#include "sglang/decoder_mtp.h"
#include "sglang/parallel/client.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/execution/tp_verify_graph.h"
#include "sglang/text/mtp/tc_vocab.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <span>
#include <unistd.h>

namespace sglang::decoder {

std::string require_sm100_device_name(int device) {
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, device), "Read decoder CUDA device properties");
    if (p.major != 10 || p.minor != 0)
        throw std::invalid_argument("The decoder requires an sm_100 CUDA device");
    return p.name;
}

bool wide_mtp_width(int lanes) {
    return lanes == wide_mtp_lanes || lanes == 2 * wide_mtp_lanes || lanes == max_wide_mtp_lanes;
}
}

namespace sglang {
namespace {

using namespace decoder;

void commit_arena(DeviceArena& arena) {
    if (arena.committed())
        return;
    constexpr auto min_ws = std::size_t{12} * 1024 * 1024 * 1024;
    const auto rem = arena.startup_remaining_bytes();
    arena.commit(rem - std::max(rem / 3, std::min(min_ws, rem / 2)));
}

void throw_parallel_cuda_error(int status, const char* msg) {
    check(static_cast<cudaError_t>(status), msg);
}

template <typename Model> void fill_rank_info(TpRuntimeInfo::Rank& e, int rank, const Model& m) {
    e.local_rank = rank;
    e.cuda_device = m.device;
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, m.device), "Read CUDA device UUID");
    std::memcpy(e.uuid, p.uuid.bytes, sizeof(e.uuid));
    e.pid = static_cast<long>(getpid());
    e.nccl_established = true;
    e.weight_bytes = m.memory->bytes();
    if (m.mtp_weights) {
        const auto& d = *m.mtp_weights;
        e.draft_weight_bytes = d.device_allocation_bytes();
        e.weight_bytes += e.draft_weight_bytes;
        e.draft_vocab_begin = d.vocab_begin();
        e.draft_vocab_rows = d.vocab_rows();
        e.draft_kv_heads = d.kv_heads();
    }
    e.lm_head = m.lm_head.values != nullptr;
    e.mtp = m.mtp_weights != nullptr;
}
}

Decoder::Decoder(const std::filesystem::path& ckpt, int dev) : Decoder(ckpt, dev, false) {
}
Decoder::Decoder(const std::filesystem::path& ckpt, int dev, bool mtp)
    : Decoder(ckpt, dev, mtp, 1) {
}

Decoder::Decoder(const std::filesystem::path& ckpt, int dev, bool mtp, int tp_size,
                 DecoderMemoryOptions mem) {
    if (tp_size != 1 && tp_size != 2)
        throw std::invalid_argument("Tensor parallel size must be 1 or 2");
    const auto devs = ((mem.parallel.api != nullptr) || tp_size == 2)
                          ? TensorParallel::place(mem.parallel, dev, tp_size)
                          : std::array{dev, -1};
    static std::mutex startup_mutex;
    const std::scoped_lock lock(startup_mutex);
    const auto root_arena = DeviceArena::start(dev, mem.gpu_memory_utilization);
    std::shared_ptr<DeviceArena> peer_arena;
    if (tp_size == 2) {
        tp_ = std::make_unique<TpRuntime>();
        tp_->device = devs[0];
        tp_->peer_device = devs[1];
        peer_arena = DeviceArena::start(tp_->peer_device, mem.gpu_memory_utilization);
        const std::size_t limits[]{
            root_arena->startup_remaining_bytes(),
            peer_arena->startup_remaining_bytes(),
        };
        tp_->group = TensorParallel::create(mem.parallel, devs.data(), tp_size, limits,
                                            throw_parallel_cuda_error);
        root_arena->enable_peer_access(tp_->peer_device);
        peer_arena->enable_peer_access(dev);
    } else if (mem.parallel.api != nullptr) {
        auto g = TensorParallel::create(mem.parallel, devs.data(), 1, nullptr,
                                        throw_parallel_cuda_error);
        single_rank_group_ = {g.release(), [](TensorParallel* v) { delete v; }};
    }
    model_ = std::make_unique<Model>(ckpt, dev, WeightSharding{0, tp_size});
    if (tp_) {
        tp_->load_peer_and_staging(ckpt);
        model_->tp = tp_.get();
        tp_->peer->tp = tp_.get();
    }
    if (mtp) {
        model_->mtp_weights =
            std::make_shared<MtpDraftWeights>(ckpt, dev, model_->memory, model_->embedding,
                                              model_->lm_head, WeightSharding{0, tp_size});
        model_->tc_vocab = model_->mtp_weights->shared_vocab();
        if (tp_) {
            auto& peer = *tp_->peer;
            peer.mtp_weights =
                std::make_shared<MtpDraftWeights>(ckpt, peer.device, peer.memory, peer.embedding,
                                                  peer.lm_head, WeightSharding{1, tp_size});
            const DeviceScope root(dev);
            check(cudaEventCreateWithFlags(&tp_->draft_input_ready, cudaEventDisableTiming),
                  "Create MTP input handoff event");
        }
    }
    commit_arena(*root_arena);
    if (peer_arena) {
        commit_arena(*peer_arena);
        fill_rank_info(tp_info_.ranks[0], 0, *model_);
        fill_rank_info(tp_info_.ranks[1], 1, *tp_->peer);
        tp_info_.world_size = tp_size;
    }
}

Decoder::~Decoder() = default;
Decoder::TpRuntime::TpRuntime() = default;

void Decoder::TpRuntime::load_peer_and_staging(const std::filesystem::path& ckpt) {
    constexpr auto rows = static_cast<std::size_t>(tp_max_forward_lanes) * hidden_size;
    constexpr auto packed_bytes = static_cast<std::size_t>(max_wide_mtp_rows) * intermediate_size;
    {
        const DeviceScope scope(peer_device);
        peer = std::make_unique<Model>(ckpt, peer_device, WeightSharding{1, 2});
    }
    for (int r = 0; r < 2; ++r) {
        const int rdev = group->device(r);
        const DeviceScope scope(rdev);
        auto& b = staging[r];
        b = std::make_unique<Allocations>(rdev);
        partials[r].attention = b->allocate<Bf16>(rows);
        partials[r].hidden = b->allocate<Bf16>(rows);
        packed[r] = b->allocate<std::uint8_t>(packed_bytes);
        b->open_stream();
        zero_cuda_async(partials[r].attention, rows * sizeof(Bf16), b->stream(),
                        "Initialize NCCL staging");
    }
    Bf16* const bufs[] = {partials[0].attention, partials[1].attention};
    const cudaStream_t streams[] = {staging[0]->stream(), staging[1]->stream()};
    group->warm_nccl(bufs, streams, rows);
    for (const auto& b : staging)
        b->close_stream();
    const DeviceScope scope(peer_device);
    staging[1]->open_stream(nullptr, cudaStreamDefault);
    peer_stream = staging[1]->stream();
}

void Decoder::quiesce() const {
    const std::array devs{model_->device, tp_ ? tp_->peer_device : -1};
    const std::span ranks(devs.data(), tp_ ? 2U : 1U);
    if (tp_)
        tp_->group->quiesce();
    if (single_rank_group_)
        single_rank_group_->quiesce();
    for (const int dev : ranks)
        quiesce_cuda_device(dev);
    if (tp_)
        tp_->close_gpu(true);
    reclaim_deferred_after_quiesce(ranks);
}

void Decoder::TpRuntime::close_gpu(bool fenced) {
    if (group && !tp_verify_graph::close(verification_capture, *group, fenced))
        throw std::runtime_error("Could not close the tensor-parallel verification graph");
    if (peer_stream != nullptr) {
        DeviceScope scope(peer_device);
        if (fenced)
            staging[1]->close_stream_after_quiesce();
        else
            staging[1]->close_stream();
        peer_stream = nullptr;
        scope.restore();
    }
    if (draft_input_ready != nullptr) {
        const DeviceScope primary(device);
        check(cudaEventDestroy(draft_input_ready), "Destroy MTP input handoff event");
        draft_input_ready = nullptr;
    }
}

Decoder::TpRuntime::~TpRuntime() {
    try {
        close_gpu(false);
    } catch (const std::exception& err) {
        static_cast<void>(std::fputs(
            (std::string("Tensor-parallel teardown: ") + err.what() + "\n").c_str(), stderr));
    }
    group.reset();
}

const decoder::TpRuntimeInfo* Decoder::tensor_parallel_info() const {
    return tp_info_.world_size > 1 ? &tp_info_ : nullptr;
}

decoder::TpArCounters Decoder::tp_ar_counters() const {
    TpArCounters c;
    if (tp_ && tp_->group)
        tp_->group->snapshot_transport(c);
    return c;
}
}
