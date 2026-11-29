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

namespace sglang {
namespace {

using namespace decoder;

void commit_arena(DeviceArena& arena) {
    if (arena.committed()) {
        return;
    }
    constexpr auto min_workspace = std::size_t{12} * 1024 * 1024 * 1024;
    const auto remaining = arena.startup_remaining_bytes();
    const auto workspace = std::max(remaining / 3, std::min(min_workspace, remaining / 2));
    arena.commit(remaining - workspace);
}

void throw_parallel_cuda_error(int status, const char* message) {
    check(static_cast<cudaError_t>(status), message);
}

}

Decoder::Decoder(const std::filesystem::path& checkpoint, int cuda_device)
    : Decoder(checkpoint, cuda_device, false) {
}

Decoder::Decoder(const std::filesystem::path& checkpoint, int cuda_device, bool enable_mtp)
    : Decoder(checkpoint, cuda_device, enable_mtp, 1) {
}

Decoder::Decoder(const std::filesystem::path& checkpoint, int cuda_device, bool enable_mtp,
                 int tensor_parallel, DecoderMemoryOptions memory) {
    if (tensor_parallel != 1 && tensor_parallel != 2) {
        throw std::invalid_argument("Tensor parallel size must be 1 or 2");
    }
    const auto devices = (memory.parallel.api != nullptr) || tensor_parallel == 2
                             ? TensorParallel::place(memory.parallel, cuda_device, tensor_parallel)
                             : std::array{cuda_device, -1};
    static std::mutex startup_mutex;
    const std::scoped_lock startup_lock(startup_mutex);
    const auto root_arena = DeviceArena::start(cuda_device, memory.gpu_memory_utilization);
    std::shared_ptr<DeviceArena> peer_arena;
    if (tensor_parallel == 2) {
        tp_ = std::make_unique<TpRuntime>();
        tp_->device = devices[0];
        tp_->peer_device = devices[1];
        peer_arena = DeviceArena::start(tp_->peer_device, memory.gpu_memory_utilization);
        const std::size_t limits[]{
            root_arena->startup_remaining_bytes(),
            peer_arena->startup_remaining_bytes(),
        };
        tp_->group = TensorParallel::create(memory.parallel, devices.data(), tensor_parallel,
                                            limits, throw_parallel_cuda_error);
        root_arena->enable_peer_access(tp_->peer_device);
        peer_arena->enable_peer_access(cuda_device);
    } else if (memory.parallel.api != nullptr) {
        auto group = TensorParallel::create(memory.parallel, devices.data(), 1, nullptr,
                                            throw_parallel_cuda_error);
        single_rank_group_ = {group.release(), [](TensorParallel* value) { delete value; }};
    }
    model_ = std::make_unique<Model>(checkpoint, cuda_device, WeightSharding{0, tensor_parallel});
    if (tp_) {
        tp_->load_peer_and_staging(checkpoint);
        model_->tp = tp_.get();
        tp_->peer->tp = tp_.get();
    }
    if (enable_mtp) {
        model_->mtp_weights = std::make_shared<MtpDraftWeights>(
            checkpoint, cuda_device, model_->memory, model_->embedding, model_->lm_head,
            model_->backend.draft, WeightSharding{0, tensor_parallel});
        model_->tc_vocab = model_->mtp_weights->shared_vocab();
        if (tp_) {
            auto& peer = *tp_->peer;
            peer.mtp_weights = std::make_shared<MtpDraftWeights>(
                checkpoint, peer.device, peer.memory, peer.embedding, peer.lm_head,
                peer.backend.draft, WeightSharding{1, tensor_parallel});
            const DeviceScope root(cuda_device);
            check(cudaEventCreateWithFlags(&tp_->draft_input_ready, cudaEventDisableTiming),
                  "Create MTP input handoff event");
        }
    }
    commit_arena(*root_arena);
    if (peer_arena) {
        commit_arena(*peer_arena);
        const auto fill = [this](int rank) {
            const Model& model = rank == 0 ? *model_ : *tp_->peer;
            auto& entry = tp_info_.ranks[rank];
            entry.local_rank = rank;
            entry.cuda_device = model.device;
            cudaDeviceProp properties{};
            check(cudaGetDeviceProperties(&properties, model.device), "Read CUDA device UUID");
            std::memcpy(entry.uuid, properties.uuid.bytes, sizeof(entry.uuid));
            entry.pid = static_cast<long>(getpid());
            entry.nccl_established = true;
            entry.weight_bytes = model.memory->bytes();
            if (model.mtp_weights) {
                const auto& draft = *model.mtp_weights;
                entry.draft_weight_bytes = draft.device_allocation_bytes();
                entry.weight_bytes += entry.draft_weight_bytes;
                entry.draft_vocab_begin = draft.vocab_begin();
                entry.draft_vocab_rows = draft.vocab_rows();
                entry.draft_kv_heads = draft.kv_heads();
            }
            entry.lm_head = model.lm_head.values != nullptr;
            entry.mtp = model.mtp_weights != nullptr;
        };
        fill(0);
        fill(1);
        tp_info_.world_size = tensor_parallel;
    }
}

Decoder::~Decoder() = default;

Decoder::TpRuntime::TpRuntime() = default;

void Decoder::TpRuntime::load_peer_and_staging(const std::filesystem::path& checkpoint) {
    constexpr auto rows = static_cast<std::size_t>(tp_max_forward_lanes) * hidden_size;
    constexpr auto packed_bytes = static_cast<std::size_t>(max_wide_mtp_rows) * intermediate_size;
    {
        const DeviceScope peer_scope(peer_device);
        peer = std::make_unique<Model>(checkpoint, peer_device, WeightSharding{1, 2});
    }
    for (int rank = 0; rank < 2; ++rank) {
        const int rank_device = group->device(rank);
        const DeviceScope scope(rank_device);
        auto& blocks = staging[rank];
        blocks = std::make_unique<Allocations>(rank_device);
        partials[rank].attention = blocks->allocate<Bf16>(rows);
        partials[rank].hidden = blocks->allocate<Bf16>(rows);
        packed[rank] = blocks->allocate<std::uint8_t>(packed_bytes);
        blocks->open_stream();
        zero_cuda_async(partials[rank].attention, rows * sizeof(Bf16), blocks->stream(),
                        "Initialize NCCL staging");
    }
    Bf16* const buffers[] = {partials[0].attention, partials[1].attention};
    const cudaStream_t streams[] = {staging[0]->stream(), staging[1]->stream()};
    group->warm_nccl(buffers, streams, rows);
    for (const auto& blocks : staging) {
        blocks->close_stream();
    }
    const DeviceScope scope(peer_device);
    staging[1]->open_stream(nullptr, cudaStreamDefault);
    peer_stream = staging[1]->stream();
}

void Decoder::quiesce() const {
    const std::array devices{model_->device, tp_ ? tp_->peer_device : -1};
    const std::span ranks(devices.data(), tp_ ? 2U : 1U);
    if (tp_) {
        tp_->group->quiesce();
    }
    if (single_rank_group_) {
        single_rank_group_->quiesce();
    }
    for (const int device : ranks) {
        quiesce_cuda_device(device);
    }
    if (tp_) {
        tp_->close_gpu(true);
    }
    reclaim_deferred_after_quiesce(ranks);
}

void Decoder::TpRuntime::close_gpu(bool device_fenced) {
    if (group && !tp_verify_graph::close(verification_capture, *group, device_fenced)) {
        throw std::runtime_error("Could not close the tensor-parallel verification graph");
    }
    if (peer_stream != nullptr) {
        DeviceScope peer_scope(peer_device);
        if (device_fenced) {
            staging[1]->close_stream_after_quiesce();
        } else {
            staging[1]->close_stream();
        }
        peer_stream = nullptr;
        peer_scope.restore();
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
    } catch (const std::exception& error) {
        static_cast<void>(std::fputs("Tensor-parallel teardown: ", stderr));
        static_cast<void>(std::fputs(error.what(), stderr));
        static_cast<void>(std::fputc('\n', stderr));
    }
    group.reset();
}

const decoder::TpRuntimeInfo* Decoder::tensor_parallel_info() const {
    return tp_info_.world_size > 1 ? &tp_info_ : nullptr;
}

decoder::TpArCounters Decoder::tp_ar_counters() const {
    TpArCounters counters;
    if (tp_ && tp_->group) {
        tp_->group->snapshot_transport(counters);
    }
    return counters;
}

}
