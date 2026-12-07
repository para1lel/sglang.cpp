#include "sglang/core/plugin_runtime.h"
#include "sglang/core/plugin_api.h"
#include "sglang/json.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <link.h>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <poll.h>
#include <pthread.h>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/eventfd.h>
#include <sys/signalfd.h>
#include <system_error>
#include <tuple>
#include <unistd.h>
#include <utility>
#include <vector>
namespace sglang::core {
namespace {
namespace fs = std::filesystem;
using Sv = std::string_view;
using Str = std::string;
using Sz = std::size_t;
using U64 = std::uint64_t;
template <class T> using Vec = std::vector<T>;
constexpr auto chk = [](bool ok, const auto& m) {
    if (!ok)
        throw std::runtime_error(m);
};
constexpr auto ia = [](bool ok, const char* m) {
    if (!ok)
        throw std::invalid_argument(m);
};
struct SemVer {
    U64 major = 0;
    U64 minor = 0;
    U64 patch = 0;
    Str pre;
};
constexpr auto parse_u64 = [](Sv s, U64& out) {
    if (s.empty() || (s.size() > 1 && s.front() == '0'))
        return false;
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
    return ec == std::errc{} && p == s.data() + s.size();
};
std::optional<SemVer> parse_semver(Sv s) {
    if (const auto plus = s.find('+'); plus != Sv::npos)
        s = s.substr(0, plus);
    Sv pre;
    if (const auto dash = s.find('-'); dash != Sv::npos) {
        if (pre = s.substr(dash + 1), s = s.substr(0, dash); pre.empty())
            return std::nullopt;
    }
    const auto d1 = s.find('.');
    const auto d2 = d1 == Sv::npos ? Sv::npos : s.find('.', d1 + 1);
    SemVer v;
    if (d2 == Sv::npos || s.find('.', d2 + 1) != Sv::npos || !parse_u64(s.substr(0, d1), v.major) ||
        !parse_u64(s.substr(d1 + 1, d2 - d1 - 1), v.minor) || !parse_u64(s.substr(d2 + 1), v.patch))
        return std::nullopt;
    return v.pre = Str(pre), v;
}
int cmp_semver(const SemVer& a, const SemVer& b) {
    if (const auto c = std::tie(a.major, a.minor, a.patch) <=> std::tie(b.major, b.minor, b.patch);
        c != 0)
        return c < 0 ? -1 : 1;
    if (a.pre.empty() != b.pre.empty())
        return a.pre.empty() ? 1 : -1;
    if (a.pre == b.pre)
        return 0;
    return a.pre < b.pre ? -1 : 1;
}
std::optional<bool> match_comp(const SemVer& ver, Sv tok) {
    Sv op = "=";
    for (const Sv p : {">=", "<=", ">", "<", "^", "~", "="})
        if (tok.starts_with(p)) {
            op = p, tok.remove_prefix(p.size());
            break;
        }
    const auto b = parse_semver(tok);
    if (!b)
        return std::nullopt;
    const int c = cmp_semver(ver, *b);
    if (op == "=")
        return c == 0;
    if (op == ">")
        return c > 0;
    if (op == ">=")
        return c >= 0;
    if (op == "<")
        return c < 0;
    if (op == "<=")
        return c <= 0;
    if (op == "~")
        return c >= 0 && cmp_semver(ver, {b->major, b->minor + 1, 0, {}}) < 0;
    SemVer hi{0, 0, b->patch + 1, {}};
    if (b->major > 0)
        hi = {b->major + 1, 0, 0, {}};
    else if (b->minor > 0)
        hi = {0, b->minor + 1, 0, {}};
    return c >= 0 && cmp_semver(ver, hi) < 0;
}
std::optional<bool> match_range(const SemVer& ver, Sv range) {
    bool any = false;
    while (true) {
        const auto bar = range.find("||");
        Sv cl = bar == Sv::npos ? range : range.substr(0, bar);
        bool ok = true;
        bool has = false;
        for (Sz st = 0; (st = cl.find_first_not_of(" \t\r\n")) != Sv::npos;) {
            cl.remove_prefix(st);
            const auto en = cl.find_first_of(" \t\r\n");
            const auto m = match_comp(ver, en == Sv::npos ? cl : cl.substr(0, en));
            if (cl.remove_prefix(en == Sv::npos ? cl.size() : en); !m)
                return std::nullopt;
            has = true, ok = ok && *m;
        }
        if (!has)
            return std::nullopt;
        if (any = any || ok; bar == Sv::npos)
            return any;
        range.remove_prefix(bar + 2);
    }
}
constexpr auto valid_name = [](const char* s) {
    return s && *s && std::ranges::all_of(Sv(s), [](char c) {
               return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                      c == '.' || c == '-' || c == '_';
           });
};
constexpr auto set_err = [](SglangErrorV1* e, Sv msg) noexcept {
    if (e) {
        const auto n = std::min(msg.size(), sizeof(e->message) - 1);
        std::memcpy(e->message, msg.data(), n), e->message[n] = '\0';
    }
    return 1;
};
constexpr auto cb_err = [](Sv pkg, Sv op, const SglangErrorV1& e) {
    const Str msg(e.message, std::ranges::find(e.message, '\0'));
    return std::runtime_error(Str(pkg) + " " + Str(op) + " failed" +
                              (msg.empty() ? "" : ": " + msg));
};
struct PluginSel {
    Str path;
    Str name;
    Str version;
    std::optional<Vec<Str>> args;
};
struct Manifest {
    Str coordinator;
    Vec<PluginSel> plugins;
};
fs::path adjacent_manifest() {
    const auto exe = fs::read_symlink("/proc/self/exe");
    const auto named = exe.parent_path() / (exe.filename().string() + ".runtime.json");
    return fs::exists(named) ? named : exe.parent_path() / "runtime.json";
}
Manifest read_manifest(const fs::path& path) {
    std::ifstream file(path);
    chk(static_cast<bool>(file), "Cannot open plugin manifest " + path.string());
    const auto doc = json::parse(Str((std::istreambuf_iterator<char>(file)), {}));
    const auto* obj = doc.object();
    const auto* entry = (obj != nullptr) ? json::get(*obj, "plugins") : nullptr;
    const auto* plugins = (entry != nullptr) ? entry->array() : nullptr;
    const auto* coord = (obj != nullptr) ? json::get(*obj, "coordinator") : nullptr;
    ia((plugins != nullptr) && obj->size() == ((coord != nullptr) ? 2U : 1U),
       "Expected manifest plugins and optional coordinator");
    Manifest out;
    if (coord != nullptr) {
        const auto name = json::get_string(*obj, "coordinator");
        ia(name && !name->empty() && name->find('\0') == Sv::npos,
           "Expected a nonempty coordinator package name");
        out.coordinator = *name;
    }
    out.plugins.reserve(plugins->size());
    for (const auto& item : *plugins) {
        const auto* f = item.object();
        const auto* args = (f != nullptr) ? json::get(*f, "args") : nullptr;
        ia((f != nullptr) && f->size() == ((args != nullptr) ? 4U : 3U),
           "Expected plugin path, name, version and optional args");
        const auto p = json::get_string(*f, "path");
        const auto n = json::get_string(*f, "name");
        const auto v = json::get_string(*f, "version");
        ia(p && !p->empty() && p->find('\0') == Sv::npos && n && !n->empty() && v && !v->empty(),
           "Expected nonempty plugin path, name and version strings");
        std::optional<Vec<Str>> pa;
        if (args != nullptr) {
            const auto* arr = args->array();
            ia(arr != nullptr, "Expected plugin args array"), pa.emplace();
            for (const auto& a : *arr) {
                const auto s = a.string();
                ia(s && s->find('\0') == Sv::npos, "Invalid plugin arg string"),
                    pa->emplace_back(*s);
            }
        }
        out.plugins.push_back(
            {(path.parent_path() / fs::path(*p)).string(), Str(*n), Str(*v), std::move(pa)});
    }
    return out;
}
struct RuntimeFailure {
    int fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    mutable std::mutex mu;
    std::optional<Str> msg;
    RuntimeFailure() {
        if (fd < 0)
            throw std::system_error(errno, std::generic_category(), "Create runtime eventfd");
    }
    ~RuntimeFailure() {
        if (fd >= 0)
            close(fd);
    }
    RuntimeFailure(const RuntimeFailure&) = delete;
    RuntimeFailure& operator=(const RuntimeFailure&) = delete;
    RuntimeFailure(RuntimeFailure&&) = delete;
    RuntimeFailure& operator=(RuntimeFailure&&) = delete;
    void report(const char* m) noexcept {
        {
            const std::scoped_lock lk(mu);
            if (msg)
                return;
            msg = ((m != nullptr) && ((*m) != 0)) ? Str(m) : Str("fatal error");
        }
        const U64 one = 1;
        (void)write(fd, &one, sizeof(one));
    }
    std::optional<Str> message() const {
        const std::scoped_lock lk(mu);
        return msg;
    }
};
struct SharedLib {
    void* h;
    explicit SharedLib(const Str& path) : h(::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
        chk(h != nullptr, "Cannot load " + path + ": " + ((h != nullptr) ? "" : ::dlerror()));
    }
    ~SharedLib() {
        if (h != nullptr)
            ::dlclose(h);
    }
    SharedLib(const SharedLib&) = delete;
    SharedLib& operator=(const SharedLib&) = delete;
    SharedLib(SharedLib&&) = delete;
    SharedLib& operator=(SharedLib&&) = delete;
    const SglangPluginV1& descriptor(const PluginSel& sel) const {
        ::dlerror();
        auto* addr = ::dlsym(h, "sglang_plugin_v1");
        if (const char* err = ::dlerror())
            throw std::runtime_error(err);
        chk(addr != nullptr, "Missing sglang_plugin_v1 entry point");
        link_map* map = nullptr;
        chk(::dlinfo(h, RTLD_DI_LINKMAP, static_cast<void*>(&map)) == 0 && (map != nullptr),
            "Cannot identify selected plugin library");
        Dl_info info{};
        void* sym_map = nullptr;
        chk(::dladdr1(addr, &info, &sym_map, RTLD_DL_LINKMAP) != 0 && sym_map == map,
            "Selected library does not define sglang_plugin_v1");
        const auto* d = reinterpret_cast<SglangPluginEntryV1>(addr)();
        chk((d != nullptr) && d->abi_version == SGLANG_PLUGIN_ABI_V1 &&
                d->struct_size >= offsetof(SglangPluginV1, validate_args),
            "Unsupported plugin ABI descriptor");
        chk(valid_name(d->name) && (d->version != nullptr) && sel.name == d->name &&
                sel.version == d->version && (d->start != nullptr) && (d->stop != nullptr) &&
                (d->capability_count == 0 ||
                 ((d->capabilities != nullptr) && (d->get_capability != nullptr))) &&
                (d->dependency_count == 0 || (d->dependencies != nullptr)),
            "Invalid plugin descriptor: " + sel.name);
        return *d;
    }
};
struct Package;
struct Provider {
    Package* pkg = nullptr;
    Sz idx = 0;
};
struct Package {
    struct Cap {
        Str name;
        SemVer version;
    };
    struct Cleanup {
        SglangCleanupV1 cb;
        void* ctx;
    };
    PluginSel sel;
    SharedLib lib;
    const SglangPluginV1& desc;
    Vec<Cap> caps;
    Vec<SglangCapabilityV1> exports;
    Vec<Provider> bindings;
    Vec<const char*> argv;
    std::shared_ptr<RuntimeFailure> failure;
    SglangHostV1 host;
    void* instance = nullptr;
    bool started = false;
    bool in_start = false;
    Vec<Cleanup> cleanups;
    Package(PluginSel s, std::shared_ptr<RuntimeFailure> f)
        : sel(std::move(s)), lib(sel.path), desc(lib.descriptor(sel)), failure(std::move(f)),
          host(SGLANG_PLUGIN_ABI_V1, sizeof(SglangHostV1), this, resolve_dep, track_cleanup,
               report_fatal) {
        caps.reserve(desc.capability_count);
        for (Sz i = 0; i < desc.capability_count; ++i) {
            const auto& c = desc.capabilities[i];
            const auto v = (c.version != nullptr) ? parse_semver(c.version) : std::nullopt;
            if (!valid_name(c.name) || !v ||
                std::ranges::find(caps, Sv(c.name), &Cap::name) != caps.end())
                throw std::runtime_error("Invalid or duplicate capability in " + sel.name);
            caps.push_back({c.name, *v});
        }
        exports.resize(caps.size());
    }
    void validate_args(const SglangPluginArgsV1& args) const {
        constexpr auto sz =
            offsetof(SglangPluginV1, validate_args) + sizeof(SglangPluginV1::validate_args);
        if (SglangErrorV1 err{}; desc.struct_size >= sz && (desc.validate_args != nullptr) &&
                                 desc.validate_args(&args, &err) != 0)
            throw cb_err(sel.name, "validate_args", err);
    }
    void start(const SglangPluginArgsV1& args) {
        in_start = true;
        SglangErrorV1 err{};
        int st = 0;
        try {
            st = desc.start(&host, &args, &instance, &err);
        } catch (...) {
            in_start = false;
            throw;
        }
        if (in_start = false; st != 0)
            throw cb_err(sel.name, "start", err);
        started = true;
        for (Sz i = 0; i < caps.size(); ++i) {
            SglangCapabilityV1 cap{};
            err = {};
            if (desc.get_capability(instance, desc.capabilities[i].name, &cap, &err) != 0 ||
                (cap.api == nullptr))
                throw cb_err(sel.name, "get_capability", err);
            exports[i] = cap;
        }
    }
    void stop() {
        if (started || (instance != nullptr)) {
            SglangErrorV1 err{};
            if (desc.stop(instance, &err) != 0)
                throw cb_err(sel.name, "stop", err);
            instance = nullptr, started = false, std::ranges::fill(exports, SglangCapabilityV1{});
        }
        while (!cleanups.empty()) {
            const auto c = cleanups.back();
            cleanups.pop_back();
            if (SglangErrorV1 err{}; c.cb(c.ctx, &err) != 0)
                throw cb_err(sel.name, "cleanup", err);
        }
    }
    static int resolve_dep(void* ctx, const char* name, SglangCapabilityV1* out,
                           SglangErrorV1* err) noexcept {
        const auto& pkg = *static_cast<Package*>(ctx);
        if (!pkg.in_start || (name == nullptr) || (out == nullptr))
            return set_err(err, "resolve requires a declared dependency during start");
        for (const auto& p : pkg.bindings)
            if (p.pkg->caps[p.idx].name == name)
                return *out = p.pkg->exports[p.idx], 0;
        return set_err(err, "Capability is not a declared dependency");
    }
    static int track_cleanup(void* ctx, SglangCleanupV1 cb, void* cb_ctx,
                             SglangErrorV1* err) noexcept {
        auto& pkg = *static_cast<Package*>(ctx);
        if (!pkg.in_start || (cb == nullptr))
            return set_err(err, "track_cleanup requires a callback during start");
        try {
            return pkg.cleanups.push_back({cb, cb_ctx}), 0;
        } catch (...) {
            return set_err(err, "Could not register cleanup callback");
        }
    }
    static void report_fatal(void* ctx, const char* msg) noexcept {
        static_cast<Package*>(ctx)->failure->report(msg);
    }
};
constexpr auto lifecycle_api = [](const SglangCapabilityV1& cap) -> const SglangLifecycleV1& {
    const auto* api = static_cast<const SglangLifecycleV1*>(cap.api);
    chk(api && api->struct_size >= sizeof(SglangLifecycleV1) && api->before_change &&
            api->after_change,
        "Invalid lifecycle coordinator capability");
    return *api;
};
struct Plan {
    Vec<Str> args;
    Vec<const char*> argv;
    Vec<std::unique_ptr<Package>> pkgs;
    std::map<Str, Vec<Provider>, std::less<>> providers;
    std::optional<Provider> coord;
    std::optional<SglangCapabilityV1> engaged;
    Vec<SglangPackageVersionV1> versions;
    Plan(Manifest manifest, Vec<Str> a, const std::shared_ptr<RuntimeFailure>& fail)
        : args(std::move(a)) {
        std::map<Str, Sz, std::less<>> by_name;
        Vec<std::unique_ptr<Package>> loaded;
        loaded.reserve(manifest.plugins.size());
        for (auto& sel : manifest.plugins) {
            sel.path = fs::canonical(sel.path).string();
            chk(by_name.emplace(sel.name, loaded.size()).second, "Duplicate package: " + sel.name);
            loaded.push_back(std::make_unique<Package>(std::move(sel), fail));
        }
        for (auto& pkg : loaded)
            for (Sz i = 0; i < pkg->caps.size(); ++i)
                providers[pkg->caps[i].name].push_back({pkg.get(), i});
        Vec<Vec<Sz>> edges(loaded.size());
        Vec<Sz> indeg(loaded.size(), 0);
        for (Sz i = 0; i < loaded.size(); ++i) {
            auto& pkg = *loaded[i];
            for (Sz d = 0; d < pkg.desc.dependency_count; ++d) {
                const auto& dep = pkg.desc.dependencies[d];
                chk(valid_name(dep.name) && (dep.version_range != nullptr),
                    "Invalid dependency in " + pkg.sel.name);
                bool amb = false;
                const auto prov = find_provider(dep.name, &amb, dep.version_range);
                if (!prov || amb)
                    throw std::runtime_error(Str(amb ? "Ambiguous" : "Missing") + " dependency " +
                                             dep.name + " for " + pkg.sel.name);
                pkg.bindings.push_back(*prov);
                const auto di = by_name.at(prov->pkg->sel.name);
                chk(di != i, "Self dependency in " + pkg.sel.name);
                edges[di].push_back(i), ++indeg[i];
            }
        }
        if (!manifest.coordinator.empty()) {
            const auto it = by_name.find(manifest.coordinator);
            chk(it != by_name.end(), "Unknown coordinator: " + manifest.coordinator);
            auto* cp = loaded[it->second].get();
            for (Sz i = 0; i < cp->caps.size(); ++i)
                if (cp->caps[i].name == SGLANG_LIFECYCLE_CAPABILITY)
                    coord = Provider{cp, i};
            chk(coord.has_value(), "Coordinator lacks lifecycle capability");
            for (const auto& [name, idx] : by_name) {
                const auto& s = loaded[idx]->sel;
                versions.push_back({s.name.c_str(), s.version.c_str()});
            }
        }
        topo_order(std::move(loaded), edges, indeg), prepare_args();
        for (const auto& pkg : pkgs)
            pkg->validate_args(args_view(*pkg));
    }
    void start(U64 gen) {
        for (auto& pkg : pkgs)
            pkg->start(args_view(*pkg));
        if (coord) {
            const auto cap = coord->pkg->exports[coord->idx];
            const SglangCompositionV1 comp{
                gen, versions.data(), versions.size(), this, resolve_comp,
            };
            engaged = cap;
            if (SglangErrorV1 err{}; lifecycle_api(cap).after_change(cap.context, &comp, &err) != 0)
                throw cb_err("lifecycle", "after_change", err);
        }
    }
    void stop(bool shutting_down) {
        if (engaged) {
            const auto cap = *engaged;
            engaged.reset();
            if (SglangErrorV1 err{}; lifecycle_api(cap).before_change(
                                         cap.context, static_cast<int>(shutting_down), &err) != 0)
                throw cb_err("lifecycle", "before_change", err);
        }
        for (auto& pkg : std::views::reverse(pkgs))
            pkg->stop();
    }
    std::optional<Provider> find_provider(Sv name, bool* amb, Sv range) const {
        const auto it = providers.find(name);
        if (it == providers.end())
            return std::nullopt;
        std::optional<Provider> match;
        for (const auto& p : it->second) {
            const auto ok = match_range(p.pkg->caps[p.idx].version, range);
            if (!ok)
                throw std::runtime_error("Invalid version range: " + Str(range));
            if (*ok) {
                if (match) {
                    if (amb != nullptr)
                        *amb = true;
                    return std::nullopt;
                }
                match = p;
            }
        }
        return match;
    }
    void topo_order(Vec<std::unique_ptr<Package>> loaded, const Vec<Vec<Sz>>& edges,
                    Vec<Sz> indeg) {
        Vec<Sz> ready;
        for (Sz i = 0; i < indeg.size(); ++i)
            if (indeg[i] == 0)
                ready.push_back(i);
        pkgs.reserve(loaded.size());
        while (!ready.empty()) {
            std::ranges::sort(
                ready, [&](Sz a, Sz b) { return loaded[a]->sel.name > loaded[b]->sel.name; });
            const auto idx = ready.back();
            ready.pop_back(), pkgs.push_back(std::move(loaded[idx]));
            for (const auto next : edges[idx])
                if (--indeg[next] == 0)
                    ready.push_back(next);
        }
        chk(pkgs.size() == loaded.size(), "Cyclic plugin dependency");
    }
    void prepare_args() {
        argv.reserve(args.size() + 1);
        for (const auto& a : args)
            argv.push_back(a.c_str());
        argv.push_back(nullptr);
        for (auto& pkg : pkgs) {
            if (!pkg->sel.args)
                continue;
            if (!args.empty())
                pkg->argv.push_back(args.front().c_str());
            for (const auto& a : *pkg->sel.args)
                pkg->argv.push_back(a.c_str());
            pkg->argv.push_back(nullptr);
        }
    }
    SglangPluginArgsV1 args_view(const Package& pkg) const noexcept {
        const auto& v = pkg.sel.args ? pkg.argv : argv;
        return {static_cast<int>(v.size() - 1), v.data()};
    }
    static int resolve_comp(void* ctx, const char* name, const char* range, SglangCapabilityV1* cap,
                            SglangErrorV1* err) noexcept {
        const SemVer zero{};
        if ((ctx == nullptr) || (name == nullptr) || ((*name) == 0) || (range == nullptr) ||
            (cap == nullptr) || !match_range(zero, range))
            return set_err(err, "Invalid composition capability lookup"), SGLANG_RESOLVE_ERROR;
        *cap = {};
        bool amb = false;
        try {
            if (const auto p = static_cast<const Plan*>(ctx)->find_provider(name, &amb, range))
                return *cap = p->pkg->exports[p->idx], SGLANG_RESOLVE_FOUND;
        } catch (...) {
            return set_err(err, "Composition capability lookup failed"), SGLANG_RESOLVE_ERROR;
        }
        return amb ? (set_err(err, "Ambiguous composition capability"), SGLANG_RESOLVE_ERROR)
                   : SGLANG_RESOLVE_NOT_FOUND;
    }
};
struct HostArgs {
    fs::path manifest;
    Vec<Str> pkg_args;
    bool help = false;
};
HostArgs parse_args(int argc, const char* const* argv) {
    HostArgs out;
    out.pkg_args.emplace_back(argv[0]);
    int i = 1;
    for (; i < argc; ++i) {
        const Sv opt = argv[i];
        if (opt == "--") {
            ++i;
            break;
        }
        if (opt == "--help" || opt == "-h") {
            out.help = true;
        } else if (opt == "--plugin-manifest") {
            ++i;
            ia(i < argc && !Sv(argv[i]).empty(), "Missing value for --plugin-manifest");
            out.manifest = fs::absolute(argv[i]);
        } else {
            out.pkg_args.emplace_back(opt);
        }
    }
    for (; i < argc; ++i)
        out.pkg_args.emplace_back(argv[i]);
    if (!out.help && out.manifest.empty())
        out.manifest = adjacent_manifest();
    return out;
}
enum class Event { reload, stop, fatal };
struct ControlSignals {
    int fd = -1;
    ControlSignals() {
        sigset_t set{};
        sigemptyset(&set);
        for (const int sig : {SIGHUP, SIGINT, SIGTERM})
            sigaddset(&set, sig);
        if (const int r = pthread_sigmask(SIG_BLOCK, &set, nullptr); r != 0)
            throw std::system_error(r, std::generic_category(), "Block control signals");
        if (fd = signalfd(-1, &set, SFD_CLOEXEC); fd < 0)
            throw std::system_error(errno, std::generic_category(), "Create signalfd");
    }
    ~ControlSignals() {
        if (fd >= 0)
            close(fd);
    }
    ControlSignals(const ControlSignals&) = delete;
    ControlSignals& operator=(const ControlSignals&) = delete;
    ControlSignals(ControlSignals&&) = delete;
    ControlSignals& operator=(ControlSignals&&) = delete;
    Event wait(int notify_fd) const {
        std::array<pollfd, 2> fds{{{notify_fd, POLLIN, 0}, {fd, POLLIN, 0}}};
        int r = poll(fds.data(), fds.size(), -1);
        while (r < 0 && errno == EINTR)
            r = poll(fds.data(), fds.size(), -1);
        if (r < 0)
            throw std::system_error(errno, std::generic_category(), "Poll runtime events");
        if ((static_cast<unsigned>(fds[0].revents) & POLLIN) != 0)
            return Event::fatal;
        signalfd_siginfo info{};
        ssize_t n = read(fd, &info, sizeof(info));
        while (n < 0 && errno == EINTR)
            n = read(fd, &info, sizeof(info));
        chk(n == sizeof(info), "Failed reading control signal");
        return info.ssi_signo == SIGHUP ? Event::reload : Event::stop;
    }
};
void print_usage(const HostArgs& args, const char* prog) {
    std::cout << "Usage: " << prog << " [--plugin-manifest PATH] [--] [package options]\n";
    const auto path = args.manifest.empty() ? adjacent_manifest() : args.manifest;
    if (args.manifest.empty() && !fs::exists(path))
        return;
    for (const auto& sel : read_manifest(path).plugins) {
        const SharedLib lib(fs::canonical(sel.path).string());
        const auto& d = lib.descriptor(sel);
        constexpr auto sz = offsetof(SglangPluginV1, usage) + sizeof(SglangPluginV1::usage);
        if (d.struct_size >= sz && (d.usage != nullptr) && ((*d.usage) != 0))
            std::cout << d.usage << (Sv(d.usage).back() == '\n' ? "" : "\n");
    }
}
}
int run_main(int argc, const char* const* argv) {
    try {
        const auto args = parse_args(argc, argv);
        if (args.help)
            return print_usage(args, argv[0]), 0;
        const ControlSignals signals;
        auto const failure = std::make_shared<RuntimeFailure>();
        U64 gen = 1;
        std::unique_ptr<Plan> plan;
        bool ok = true;
        try {
            plan = std::make_unique<Plan>(read_manifest(args.manifest), args.pkg_args, failure),
            plan->start(gen);
        } catch (const std::exception& e) {
            std::cerr << "Startup failed: " << e.what() << '\n', ok = false;
        }
        while (ok && signals.wait(failure->fd) == Event::reload) {
            try {
                plan->stop(false), plan.reset();
                plan = std::make_unique<Plan>(read_manifest(args.manifest), args.pkg_args, failure);
                plan->start(++gen);
            } catch (const std::exception& e) {
                std::cerr << "Plugin update failed: " << e.what() << '\n', ok = false;
            }
        }
        bool stopped = true;
        if (plan) {
            try {
                plan->stop(true);
            } catch (const std::exception& e) {
                std::cerr << "Shutdown failed: " << e.what() << '\n', stopped = false;
            }
        }
        if (const auto fatal = failure->message())
            return std::cerr << "Plugin fatal error: " << *fatal << '\n', 1;
        return ok && stopped ? 0 : 1;
    } catch (const std::exception& e) {
        return std::cerr << e.what() << '\n', 1;
    }
}
}
