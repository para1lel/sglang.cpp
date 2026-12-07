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
struct SglangOpsSm100TensorEncoderV1 {
    void* entry = nullptr;
    cudaError_t status = cudaSuccess;
};
namespace sglang {
using Opt = std::optional<cudaError_t>;
namespace sm100_host {
namespace {
constexpr int max_devices = 64;
struct DeviceState {
    std::once_flag once;
    cudaError_t status = cudaSuccess;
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
    for (const auto [out, attr] : qs) {
        if (st.status != cudaSuccess)
            break;
        st.status = cudaDeviceGetAttribute(out, attr, dev);
    }
    st.supported = st.status == cudaSuccess && maj == 10 && min == 0;
}
}
const static SglangOpsSm100TensorEncoderV1& cached_encoder() {
    static const auto enc = [] {
        SglangOpsSm100TensorEncoderV1 r;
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
cudaError_t stream_device(cudaStream_t st, int& dev) {
    if (const auto s = cudaGetDevice(&dev); s != cudaSuccess)
        return s;
    int bound = 0;
    if (const auto s = cudaStreamGetDevice(st, &bound); s != cudaSuccess)
        return s;
    return bound == dev ? cudaSuccess : cudaErrorInvalidResourceHandle;
}
Opt query_device(int dev, DeviceInfo& info) {
    static DeviceState states[max_devices];
    if (dev < 0 || dev >= max_devices)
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
Opt stream_info(cudaStream_t st, DeviceInfo& info) {
    int dev = -1;
    if (const auto s = stream_device(st, dev); s != cudaSuccess)
        return s;
    return query_device(dev, info);
}
Opt tma_encoder(PFN_cuTensorMapEncodeTiled_v12000& enc) {
    const auto& e = cached_encoder();
    if (e.status == cudaErrorNotSupported || (e.status == cudaSuccess && (e.entry == nullptr)))
        return std::nullopt;
    if (e.status != cudaSuccess)
        return e.status;
    enc = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(e.entry);
    return cudaSuccess;
}
cudaError_t configure_dynamic_smem(const void* k, int bytes) {
    return cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}
Opt configure_dynamic_smem(const void* k, int bytes, int max_optin) {
    auto unavail = [](cudaError_t s) {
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
    return unavail(s) ? std::nullopt : Opt(s);
}
cudaError_t take_launch_status(cudaError_t direct) {
    const auto rec = cudaGetLastError();
    return (direct == cudaSuccess ||
            (!ops_sm100::terminal_cuda_error(direct) && ops_sm100::terminal_cuda_error(rec)))
               ? rec
               : direct;
}
Opt driver_status_or_skip(CUresult r) {
    if (r == CUDA_ERROR_NOT_SUPPORTED) {
        const auto rec = cudaGetLastError();
        return (rec == cudaSuccess || rec == cudaErrorNotSupported) ? std::nullopt : Opt(rec);
    }
    return take_launch_status(ops_sm100::cuda_driver_status(r));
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
Opt prepare_launch(cudaStream_t st, LaunchTarget& tgt) {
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
    int dev, rblks, kblks;
    SplitPlan plan;
};
struct SplitWork {
    int rblks, kblks, fixed, per_blk;
};
int resident_ctas(const void* k, const LaunchTarget& tgt, SplitPlan p) {
    const auto [sp, bytes] = p;
    if (sp == 1) {
        int b = 0;
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k, threads, bytes) == cudaSuccess
                   ? b * tgt.sm_count
                   : 0;
    }
    cudaLaunchAttribute a{};
    a.id = cudaLaunchAttributeClusterDimension;
    a.val.clusterDim = {static_cast<unsigned>(sp), 1, 1};
    cudaLaunchConfig_t c{};
    c.gridDim = dim3(sp);
    c.blockDim = dim3(threads);
    c.dynamicSmemBytes = bytes;
    c.attrs = &a;
    c.numAttrs = 1;
    int cl = 0;
    return cudaOccupancyMaxActiveClusters(&cl, k, &c) == cudaSuccess ? cl * sp : 0;
}
SplitPlan compute_plan(const void* k, const LaunchTarget& tgt, SplitWork w, int lim) {
    const auto [rb, kb, fx, pb] = w;
    SplitPlan best{0, 0};
    SplitPlan fb{0, 0};
    int bctas = 0;
    for (int sp = 1; sp <= std::min(max_splits, kb); ++sp) {
        const int bytes = fx + ((kb + sp - 1) / sp * pb);
        if (bytes > lim)
            continue;
        if (fb.splits == 0)
            fb = {sp, bytes};
        if (const int ctas = rb * sp; ctas > bctas && ctas <= resident_ctas(k, tgt, {sp, bytes})) {
            best = {sp, bytes};
            bctas = ctas;
        }
    }
    return best.splits != 0 ? best : fb;
}
}
cudaError_t plan_splits(const void* k, const LaunchTarget& tgt, int rb, int kb, int fx, int pb,
                        SplitPlan& plan) {
    static std::mutex mu;
    static std::vector<PlanEntry> cache;
    std::scoped_lock lock(mu);
    for (const auto& e : cache)
        if (e.kernel == k && e.dev == tgt.device && e.rblks == rb && e.kblks == kb) {
            plan = e.plan;
            return cudaSuccess;
        }
    int lim = 0;
    if (const auto s = configure(k, tgt.device, lim); s != cudaSuccess)
        return s;
    plan = compute_plan(k, tgt, {rb, kb, fx, pb}, lim);
    cache.push_back({k, tgt.device, rb, kb, plan});
    return cudaSuccess;
}
Opt prepare_gate_cluster(const void* k, const LaunchTarget& tgt, GateClusterWork work) {
    const auto [cl, bytes] = work;
    struct Res {
        const void* kernel;
        int bytes, active;
    };
    static std::mutex mu;
    static Res res[max_devices]{};
    if (static_cast<unsigned>(tgt.device) >= max_devices)
        return cudaErrorInvalidDevice;
    std::scoped_lock lock(mu);
    auto& e = res[tgt.device];
    if (e.kernel != k || e.bytes != bytes) {
        int ok = 0;
        if (const auto s = cudaDeviceGetAttribute(&ok, cudaDevAttrClusterLaunch, tgt.device);
            s != cudaSuccess)
            return s;
        if (ok == 0) {
            e = {k, bytes, -1};
            return std::nullopt;
        }
        int lim = 0;
        if (const auto s = configure(k, tgt.device, lim); s != cudaSuccess)
            return s;
        e = {k, bytes, bytes <= lim ? resident_ctas(k, tgt, {2, bytes}) : 0};
    }
    return e.active < 2 * cl ? std::nullopt : Opt(cudaSuccess);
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
    const cuuint64_t dims[] = {static_cast<cuuint64_t>(sh.width), static_cast<cuuint64_t>(sh.rows)};
    const cuuint64_t str[] = {static_cast<cuuint64_t>(sh.width) * sh.element_bytes};
    const cuuint32_t box[] = {
        static_cast<cuuint32_t>(128 / sh.element_bytes),
        static_cast<cuuint32_t>(sh.box_rows),
    };
    const cuuint32_t estr[] = {1, 1};
    return enc(&m, sh.type, 2, reinterpret_cast<void*>(reinterpret_cast<CUdeviceptr>(d)), dims, str,
               box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, pr,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
cudaError_t launch_split(const void* k, dim3 g, int bytes, void** args, cudaStream_t st,
                         unsigned cl) {
    return launch_split(k, g, bytes, args, st, cl, dim3(threads));
}
cudaError_t launch_split(const void* k, dim3 g, int bytes, void** args, cudaStream_t st,
                         unsigned cl, dim3 blk) {
    cudaLaunchAttribute a[2]{};
    a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[0].val.programmaticStreamSerializationAllowed = 1;
    a[1].id = cudaLaunchAttributeClusterDimension;
    a[1].val.clusterDim = {cl, 1, 1};
    cudaLaunchConfig_t c{};
    c.gridDim = g;
    c.blockDim = blk;
    c.dynamicSmemBytes = bytes;
    c.stream = st;
    c.attrs = a;
    c.numAttrs = cl > 1 ? 2 : 1;
    return cudaLaunchKernelExC(&c, k, args);
}
cudaError_t configure(const void* k, int dev, int& lim) {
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
