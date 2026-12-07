#ifndef SGLANG_SERVICE_CONTROL_H
#define SGLANG_SERVICE_CONTROL_H
#include "sglang/core/plugin_api.h"
#define SGLANG_SERVICE_CONTROL_CAPABILITY "sglang.service.control"
#define SGLANG_SERVICE_CONTROL_VERSION "1.0.0"
#ifndef __cplusplus
typedef struct SglangServiceHooksV1 SglangServiceHooksV1;
typedef struct SglangServiceControlV1 SglangServiceControlV1;
#endif
struct SglangServiceHooksV1 {
    uint32_t struct_size;
    int (*open)(void* context, const SglangCompositionV1* composition, SglangErrorV1* error);
    void (*close)(void* context, int shutting_down);
    int (*quiesce)(void* context, SglangErrorV1* error);
    int (*ready)(void* context);
};
struct SglangServiceControlV1 {
    uint32_t struct_size;
    int (*add_hooks)(void* context, const SglangServiceHooksV1* hooks, void* hook_context,
                     uint64_t* registration_id, SglangErrorV1* error);
    int (*remove_hooks)(void* context, uint64_t registration_id, SglangErrorV1* error);
};
#ifdef __cplusplus
    #include <condition_variable>
    #include <mutex>
    #include <string>
    #include <utility>
    #include <vector>
namespace sglang::server {
class Telemetry;
enum class ServicePhase { offline, active, draining };
struct ServiceState {
    std::uint64_t generation = 0, active_requests = 0;
    ServicePhase phase = ServicePhase::offline;
};
class ServiceControl {
  public:
    explicit ServiceControl(Telemetry& telemetry);
    ~ServiceControl();
    ServiceControl(const ServiceControl&) = delete;
    ServiceControl& operator=(const ServiceControl&) = delete;
    ServiceControl(ServiceControl&&) = delete;
    ServiceControl& operator=(ServiceControl&&) = delete;
    SglangCapabilityV1 capability() noexcept;
    void activate(std::vector<std::pair<std::string, std::string>> plugins);
    void begin_shutdown();
    void wait_idle();
    void quiesce_hooks();
    bool admit(std::uint64_t& admitted_ns);
    void complete(std::uint64_t admitted_ns, bool bad, bool discard) noexcept;
    void record_rejection() noexcept;
    ServiceState state() const noexcept;
    bool active() const noexcept;

  private:
    struct Hook {
        std::uint64_t id = 0;
        SglangServiceHooksV1 api{};
        void* ctx = nullptr;
    };
    static int c_add(void* ctx, const SglangServiceHooksV1* h, void* hc, uint64_t* id,
                     SglangErrorV1* e) noexcept;
    static int c_rem(void* ctx, uint64_t id, SglangErrorV1* e) noexcept;
    Telemetry* tel_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    ServiceState st_{};
    std::uint64_t next_id_ = 1;
    std::vector<Hook> hooks_;
};
}
#endif
#endif
