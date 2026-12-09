#include "sglang/ops/cuda_status.h"
#include "sglang/ops/sm100_host.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/decode_proj_sm100.cuh"
#include "sglang/text/target_fp8.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <functional>
#include <mutex>
#include <vector>
namespace sglang {
namespace decode_proj {
struct TensorEncoder {
    void* entry = nullptr;
    CuErr status = cudaSuccess;
};
}
namespace sm100_host {
namespace {
constexpr int max_devices = 64;
struct DeviceState {
    std::once_flag once;
    CuErr status = cudaSuccess;
    bool supported = false;
    DeviceInfo info{};
};
void populate_device(int dev, DeviceState& st) {
    int maj = 0;
    int min = 0;
    st.info.device = dev;
    const std::pair<int*, cudaDeviceAttr> qs[] = {
        {&maj, cudaDevAttrComputeCapabilityMajor},
        {&min, cudaDevAttrComputeCapabilityMinor},
        {&st.info.sm_count, cudaDevAttrMultiProcessorCount},
        {&st.info.max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin},
    };
    for (const auto [out, attr] : qs)
        if (st.status == cudaSuccess)
            st.status = cudaDeviceGetAttribute(out, attr, dev);
    st.supported = st.status == cudaSuccess && maj == 10 && min == 0;
}
}
const static decode_proj::TensorEncoder& cached_encoder() {
    static const auto enc = [] {
        decode_proj::TensorEncoder r;
        const auto prev = cudaPeekAtLastError();
        r.status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &r.entry, 12000,
                                                    cudaEnableDefault, nullptr);
        if (prev == cudaSuccess && r.status == cudaErrorNotSupported &&
            cudaPeekAtLastError() == r.status)
            (void)cudaGetLastError();
        return r;
    }();
    return enc;
}
CuErr stream_device(CuSt st, int& dev) {
    int bound = 0;
    auto s = cudaGetDevice(&dev);
    if (s == cudaSuccess)
        s = cudaStreamGetDevice(st, &bound);
    if (s != cudaSuccess)
        return s;
    return bound == dev ? cudaSuccess : cudaErrorInvalidResourceHandle;
}
OptErr query_device(int dev, DeviceInfo& info) {
    static DeviceState states[max_devices];
    if (static_cast<unsigned>(dev) >= max_devices)
        return std::nullopt;
    auto& st = states[dev];
    std::call_once(st.once, populate_device, dev, std::ref(st));
    if (st.status != cudaSuccess)
        return st.status;
    if (!st.supported)
        return std::nullopt;
    info = st.info;
    return cudaSuccess;
}
OptErr stream_info(CuSt st, DeviceInfo& info) {
    int dev = -1;
    const auto s = stream_device(st, dev);
    return s != cudaSuccess ? OptErr(s) : query_device(dev, info);
}
OptErr tma_encoder(PFN_cuTensorMapEncodeTiled_v12000& enc) {
    const auto& e = cached_encoder();
    if (e.status == cudaErrorNotSupported || (e.status == cudaSuccess && e.entry == nullptr))
        return std::nullopt;
    if (e.status != cudaSuccess)
        return e.status;
    enc = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(e.entry);
    return cudaSuccess;
}
CuErr configure_dynamic_smem(const void* k, int bytes) {
    return cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}
OptErr configure_dynamic_smem(const void* k, int bytes, int max_optin) {
    auto unavail = [](CuErr s) {
        return s == cudaErrorInvalidDeviceFunction || s == cudaErrorNoKernelImageForDevice;
    };
    cudaFuncAttributes a{};
    auto s = cudaFuncGetAttributes(&a, k);
    if (unavail(s))
        return std::nullopt;
    if (s != cudaSuccess)
        return s;
    if (static_cast<std::size_t>(max_optin) < static_cast<std::size_t>(bytes) + a.sharedSizeBytes)
        return std::nullopt;
    s = configure_dynamic_smem(k, bytes);
    return unavail(s) ? std::nullopt : OptErr(s);
}
CuErr take_launch_status(CuErr direct) {
    const auto rec = cudaGetLastError();
    return (direct == cudaSuccess ||
            (!ops_qwen::terminal_cuda_error(direct) && ops_qwen::terminal_cuda_error(rec)))
               ? rec
               : direct;
}
OptErr driver_status_or_skip(CUresult r) {
    if (r == CUDA_ERROR_NOT_SUPPORTED) {
        const auto rec = cudaGetLastError();
        return (rec == cudaSuccess || rec == cudaErrorNotSupported) ? std::nullopt : OptErr(rec);
    }
    return take_launch_status(ops_qwen::cuda_driver_status(r));
}
}
bool target_fp8_wide_rows(int n) {
    return n > text_target_fp8_max_rows && n <= text_target_fp8_m160_rows;
}
namespace decode_proj {
constexpr int max_devices = 64;
int bf16_columns(int rows) {
    if (rows <= bf16_small_columns)
        return bf16_small_columns;
    return rows <= 32 ? 32 : tile_cols;
}
OptErr prepare_launch(CuSt st, LaunchTarget& tgt) {
    sm100_host::DeviceInfo info{};
    if (const auto s = sm100_host::stream_info(st, info); !s || *s != cudaSuccess)
        return s;
    PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
    if (const auto s = sm100_host::tma_encoder(enc); !s || *s != cudaSuccess)
        return s;
    tgt = {info.device, info.sm_count, &sm100_host::cached_encoder()};
    return cudaSuccess;
}
bool aligned16(const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
}
namespace {
struct PlanEntry {
    const void* kernel;
    int dev, rblks, kblks, fx, pb, cta_threads;
    SplitPlan plan;
};
int resident_ctas(const void* k, const LaunchTarget& tgt, SplitPlan p, int cta_threads) {
    const auto [sp, bytes] = p;
    if (sp == 1) {
        int b = 0;
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k, cta_threads, bytes) ==
                       cudaSuccess
                   ? b * tgt.sm_count
                   : 0;
    }
    cudaLaunchAttribute a{};
    a.id = cudaLaunchAttributeClusterDimension;
    a.val.clusterDim = {static_cast<unsigned>(sp), 1, 1};
    cudaLaunchConfig_t c{
        dim3(sp), dim3(cta_threads), static_cast<std::size_t>(bytes), nullptr, &a, 1,
    };
    int cl = 0;
    return cudaOccupancyMaxActiveClusters(&cl, k, &c) == cudaSuccess ? cl * sp : 0;
}
struct TmaCacheKey {
    const void* ptr = nullptr;
    int rows = 0, width = 0, box_rows = 0, element_bytes = 0;
    CUtensorMapDataType type = CU_TENSOR_MAP_DATA_TYPE_UINT8;
    CUtensorMapL2promotion pr = CU_TENSOR_MAP_L2_PROMOTION_NONE;
    bool operator==(const TmaCacheKey& o) const = default;
};
struct TmaCacheEntry {
    TmaCacheKey key{};
    CUtensorMap map{};
    bool valid = false;
};
constexpr std::size_t tma_cache_sets = 512;
constexpr std::size_t tma_cache_ways = 4;
struct TmaCacheSet {
    TmaCacheEntry ways[tma_cache_ways]{};
    std::uint8_t next = 0;
};
std::size_t tma_cache_hash(const TmaCacheKey& k) {
    auto h = reinterpret_cast<std::uintptr_t>(k.ptr) >> 4;
    h ^= static_cast<std::size_t>(k.rows) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<std::size_t>(k.width) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<std::size_t>(k.box_rows) * 0x94d049bb133111ebULL;
    h ^= (static_cast<std::size_t>(k.type) << 8) ^ static_cast<std::size_t>(k.pr);
    return (h ^ (h >> 16) ^ (h >> 32)) & (tma_cache_sets - 1);
}
}
CuErr plan_splits(const void* k, const LaunchTarget& tgt, int rb, int kb, int fx, int pb,
                  SplitPlan& plan, int cta_threads) {
    static std::mutex mu;
    static std::vector<PlanEntry> cache;
    std::scoped_lock lock(mu);
    for (const auto& e : cache)
        if (e.kernel == k && e.dev == tgt.device && e.rblks == rb && e.kblks == kb && e.fx == fx &&
            e.pb == pb && e.cta_threads == cta_threads) {
            plan = e.plan;
            return cudaSuccess;
        }
    int lim = 0;
    if (const auto s = configure(k, tgt.device, lim); s != cudaSuccess)
        return s;
    SplitPlan best{0, 0};
    SplitPlan fb{0, 0};
    int bctas = 0;
    for (int sp = 1; sp <= std::min(max_splits, kb); ++sp) {
        const int bytes = fx + ((kb + sp - 1) / sp * pb);
        if (bytes > lim)
            continue;
        if (fb.splits == 0)
            fb = {sp, bytes};
        if (const int ctas = rb * sp;
            ctas > bctas && ctas <= resident_ctas(k, tgt, {sp, bytes}, cta_threads)) {
            best = {sp, bytes};
            bctas = ctas;
        }
    }
    plan = best.splits != 0 ? best : fb;
    cache.push_back({k, tgt.device, rb, kb, fx, pb, cta_threads, plan});
    return cudaSuccess;
}
OptErr prepare_gate_cluster(const void* k, const LaunchTarget& tgt, GateClusterWork work,
                            int cta_threads) {
    const auto [cl, bytes] = work;
    struct Res {
        const void* kernel;
        int bytes, cta_threads, active;
    };
    static std::mutex mu;
    static std::vector<Res> res[max_devices];
    if (static_cast<unsigned>(tgt.device) >= max_devices)
        return cudaErrorInvalidDevice;
    std::scoped_lock lock(mu);
    auto& entries = res[tgt.device];
    for (const auto& e : entries)
        if (e.kernel == k && e.bytes == bytes && e.cta_threads == cta_threads)
            return e.active < 2 ? std::nullopt : OptErr(cudaSuccess);
    int ok = 0;
    if (const auto s = cudaDeviceGetAttribute(&ok, cudaDevAttrClusterLaunch, tgt.device);
        s != cudaSuccess)
        return s;
    if (ok == 0) {
        entries.push_back({k, bytes, cta_threads, -1});
        return std::nullopt;
    }
    int lim = 0;
    if (const auto s = configure(k, tgt.device, lim); s != cudaSuccess)
        return s;
    const int active = bytes <= lim ? resident_ctas(k, tgt, {2, bytes}, cta_threads) : 0;
    entries.push_back({k, bytes, cta_threads, active});
    (void)cl;
    return active < 2 ? std::nullopt : OptErr(cudaSuccess);
}
CUresult encode_map(const LaunchTarget& tgt, CUtensorMap& m, const void* d, CUtensorMapDataType t,
                    int eb, int r, int w, int br) {
    return encode_tiled_map(tgt, m, d, {t, eb, r, w, br}, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
}
CUresult encode_tiled_map(const LaunchTarget& tgt, CUtensorMap& m, const void* d, TiledMapShape sh,
                          CUtensorMapL2promotion pr) {
    return encode_tiled_map(reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(tgt.encoder->entry),
                            m, d, sh, pr);
}
CUresult encode_tiled_map(PFN_cuTensorMapEncodeTiled_v12000 enc, CUtensorMap& m, const void* d,
                          TiledMapShape sh, CUtensorMapL2promotion pr) {
    thread_local TmaCacheSet cache[tma_cache_sets];
    const TmaCacheKey key{d, sh.rows, sh.width, sh.box_rows, sh.element_bytes, sh.type, pr};
    auto& set = cache[tma_cache_hash(key)];
    for (const auto& e : set.ways) {
        if (e.valid && e.key == key) {
            m = e.map;
            return CUDA_SUCCESS;
        }
    }
    const cuuint64_t dims[] = {static_cast<cuuint64_t>(sh.width), static_cast<cuuint64_t>(sh.rows)};
    const cuuint64_t str[] = {static_cast<cuuint64_t>(sh.width) * sh.element_bytes};
    const cuuint32_t box[] = {
        static_cast<cuuint32_t>(128 / sh.element_bytes),
        static_cast<cuuint32_t>(sh.box_rows),
    };
    const cuuint32_t estr[] = {1, 1};
    const auto r = enc(&m, sh.type, 2, reinterpret_cast<void*>(reinterpret_cast<CUdeviceptr>(d)),
                       dims, str, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                       CU_TENSOR_MAP_SWIZZLE_128B, pr, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r == CUDA_SUCCESS) {
        auto& slot = set.ways[set.next];
        set.next = static_cast<std::uint8_t>((static_cast<std::size_t>(set.next) + 1U) &
                                             (tma_cache_ways - 1U));
        slot = {key, m, true};
    }
    return r;
}
CuErr launch_split(const void* k, dim3 g, int bytes, void** args, CuSt st, unsigned cl) {
    return launch_split(k, g, bytes, args, st, cl, dim3(threads));
}
CuErr launch_split(const void* k, dim3 g, int bytes, void** args, CuSt st, unsigned cl, dim3 blk) {
    cudaLaunchAttribute a[2]{};
    a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[0].val.programmaticStreamSerializationAllowed = 1;
    a[1].id = cudaLaunchAttributeClusterDimension;
    a[1].val.clusterDim = {cl, 1, 1};
    cudaLaunchConfig_t c{g, blk, static_cast<std::size_t>(bytes), st, a, cl > 1 ? 2U : 1U};
    return cudaLaunchKernelExC(&c, k, args);
}
CuErr configure(const void* k, int dev, int& lim) {
    struct KLim {
        const void* kernel;
        int bytes;
    };
    static std::mutex mu;
    static std::vector<KLim> lims[max_devices];
    if (static_cast<unsigned>(dev) >= max_devices)
        return cudaErrorInvalidDevice;
    std::scoped_lock lock(mu);
    auto& es = lims[dev];
    for (const auto& e : es)
        if (e.kernel == k) {
            lim = e.bytes;
            return cudaSuccess;
        }
    int optin = 0;
    auto s = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes a{};
    if (s == cudaSuccess)
        s = cudaFuncGetAttributes(&a, k);
    lim = optin - static_cast<int>(a.sharedSizeBytes);
    if (s == cudaSuccess)
        s = sm100_host::configure_dynamic_smem(k, lim);
    if (s == cudaSuccess)
        es.push_back({k, lim});
    return s;
}
}
}
