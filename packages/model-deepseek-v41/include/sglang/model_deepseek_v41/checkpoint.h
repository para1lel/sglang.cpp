#pragma once

#include "sglang/ops/deepseek_v41.h"

#include <array>
#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>

struct SglangCapabilityV1;

namespace sglang::deepseek_v41 {

inline constexpr int dep_ranks = 4;
inline constexpr int hidden_width = 5120;
inline constexpr int vocabulary = 129280;
inline constexpr int max_positions = 1048576;
inline constexpr int target_layers = 40;
inline constexpr float rms_epsilon = 1e-20F;

class WeightStorage;
class Checkpoint;
class MegaMoeWeights;

enum class TargetFfn { nccl, mega_moe };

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
               TargetFfn target_ffn, bool load_draft, SglangCapabilityV1 execution,
               double utilization);
    static RankWeights load_vision(const std::filesystem::path& directory, int device,
                                   SglangCapabilityV1 execution, double utilization);
    const RankWeights& rank(size_t rank) const;
    TargetFfn target_ffn() const noexcept;
    const std::string& identity() const noexcept;

  private:
    Checkpoint(const std::filesystem::path& directory, const std::array<int, dep_ranks>& devices,
               TargetFfn target_ffn, bool load_draft, bool vision_only,
               SglangCapabilityV1 execution, double utilization);
    TargetFfn target_ffn_;
    std::array<RankWeights, dep_ranks> ranks_;
    std::string identity_;
};

}
