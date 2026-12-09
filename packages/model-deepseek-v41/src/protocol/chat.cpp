#include "sglang/model_deepseek_v41/chat.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <vector>
namespace sglang::deepseek_v41 {
namespace {
using S = std::string;
using Sv = std::string_view;
using IA = std::invalid_argument;
using O = OrderedObject;
using A = Array;
using V = Value;
constexpr Sv kBos = "<｜begin▁of▁sentence｜>";
constexpr Sv kAsst = "<｜Assistant｜>";
constexpr Sv kSys = "<｜System｜>";
constexpr Sv kUser = "<｜User｜>";
constexpr Sv kRem = "<｜latest_reminder｜>";
constexpr Sv kToolPre =
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can "
    "invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter "
    "name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n"
    "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. "
    "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and "
    "set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST "
    "output your complete reasoning inside <think>...</think> BEFORE any tool calls or final "
    "response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n"
    "### Available Tool Schemas\n\n";
constexpr auto in = [](Sv s, std::initializer_list<Sv> xs) {
    return std::ranges::find(xs, s) != xs.end();
};
constexpr auto chk = [](bool ok, const char* m) {
    if (!ok)
        throw IA(m);
};
constexpr auto arr = [](const O& o, Sv k) -> const A& {
    static const A empty;
    const auto* f = supplied(o, k);
    if (!f)
        return empty;
    if (const auto* a = f->array())
        return *a;
    throw IA("Expected an array for " + S(k));
};
constexpr auto txt = [](const O& o, Sv k) -> Sv {
    const auto* f = supplied(o, k);
    if (!f)
        return {};
    if (const auto s = f->string())
        return *s;
    throw IA("Expected a string for " + S(k));
};
constexpr auto flg = [](const O& o, Sv k, bool fb) {
    const auto* f = supplied(o, k);
    if (!f)
        return fb;
    if (const auto b = f->boolean())
        return *b;
    throw IA("Expected a boolean for " + S(k));
};
constexpr auto fn_def = [](const V& tool) -> const O& {
    const auto& d = object(tool, "tool");
    const auto* fn = supplied(d, "function");
    return chk(txt(d, "type") == "function" && fn, "Only function tools are supported"),
           object(*fn, "tool function");
};
constexpr auto fn_call = [](const O& c) -> const O& {
    const auto* fn = supplied(c, "function");
    return chk(fn != nullptr, "Expected a function in assistant tool_calls"),
           object(*fn, "tool call function");
};
int budget(const O& c) {
    const auto* e = supplied(c, "reasoning_effort");
    if ((e == nullptr) || in(e->string().value_or(""), {"high", "xhigh", "none"}))
        return 75;
    if (e->string() == "low")
        return 50;
    if (e->string() == "medium")
        return 62;
    if (e->string() == "max")
        return 100;
    if (const auto b = e->unsigned_integer(); b && *b >= 1 && *b <= 100)
        return static_cast<int>(*b);
    throw IA("Expected reasoning_effort from 1 through 100, none, low, medium, high, xhigh, or "
             "max");
}
bool think_on(const O& c) {
    if (const auto* e = supplied(c, "reasoning_effort"); (e != nullptr) && e->string() == "none")
        return false;
    if (supplied(c, "thinking_mode") == nullptr)
        return (supplied(c, "thinking") != nullptr) || (supplied(c, "enable_thinking") != nullptr)
                   ? flg(c, "thinking", false) || flg(c, "enable_thinking", false)
                   : true;
    const auto m = txt(c, "thinking_mode");
    return chk(m == "chat" || m == "thinking", "Expected thinking_mode to be chat or thinking"),
           m == "thinking";
}
enum class ToolChoice : int32_t {
    none = SGLANG_MODEL_TOOLS_NONE_V2,
    automatic = SGLANG_MODEL_TOOLS_AUTO_V2,
    required = SGLANG_MODEL_TOOLS_REQUIRED_V2,
    named = SGLANG_MODEL_TOOLS_NAMED_V2,
};
struct ChatTools {
    A tools;
    ToolChoice choice = ToolChoice::automatic;
    bool parallel = true;
    bool strict = false;
};
void put_flt(S& out, double v, bool wire) {
    if (std::isnan(v)) {
        out += std::signbit(v) ? "-n.n" : "n.n";
        return;
    }
    if (std::isinf(v)) {
        out += S(v < 0 ? "-" : "") + (wire ? "1e999" : "Infinity");
        return;
    }
    char b[64];
    const auto a = std::abs(v);
    const auto fmt = a == 0 || (a >= 1e-4 && a < 1e16) ? std::chars_format::fixed
                                                       : std::chars_format::scientific;
    const Sv sp(b, static_cast<std::size_t>(std::to_chars(b, b + sizeof(b), v, fmt).ptr - b));
    out += sp, out += sp.find_first_of(".eE") == Sv::npos ? ".0" : "";
}
void put_scalar(S& out, const V& v, bool wire) {
    if (const auto s = v.string())
        json::append_quoted(out, *s, true);
    else if (const auto i = v.signed_integer())
        out += std::to_string(*i);
    else if (const auto u = v.unsigned_integer())
        out += std::to_string(*u);
    else if (const auto* w = v.wide_integer())
        out += w->digits;
    else if (const auto n = v.number())
        put_flt(out, *n, wire);
    else if (const auto b = v.boolean())
        out += *b ? "true" : "false";
    else if (v.is_null())
        out += "null";
    else
        throw std::logic_error("Expected a value from ordered JSON");
}
struct JsonFrame {
    const O* o;
    const A* a;
    std::size_t i = 0;
};
const V* next_json_frame(std::vector<JsonFrame>& st, S& out, bool cmp) {
    while (!st.empty()) {
        auto& f = st.back();
        const bool is_o = f.o != nullptr;
        if (f.i == (is_o ? f.o->size() : f.a->size())) {
            out += is_o ? '}' : ']', st.pop_back();
            continue;
        }
        if (f.i != 0)
            out += cmp ? "," : ", ";
        if (!is_o)
            return &(*f.a)[f.i++];
        const auto& [k, v] = (*f.o)[f.i++];
        return json::append_quoted(out, k, true), out += cmp ? ":" : ": ", &v;
    }
    return nullptr;
}
S ser_json(const V& root, bool cmp, bool wire) {
    S out;
    std::vector<JsonFrame> st;
    for (const auto* cur = &root; cur != nullptr; cur = next_json_frame(st, out, cmp)) {
        if (const auto* o = cur->ordered_object())
            out += '{', st.emplace_back(o, nullptr, 0);
        else if (const auto* a = cur->array())
            out += '[', st.emplace_back(nullptr, a, 0);
        else
            put_scalar(out, *cur, wire);
    }
    return out;
}
S chat_template_json(const V& v) {
    return ser_json(v, false, false);
}
S model_json(const V& v) {
    return ser_json(v, true, true);
}
ChatTools pick_tools(const O& c) {
    const auto& defs = arr(c, "tools");
    const auto* ch = supplied(c, "tool_choice");
    const auto mode = (ch != nullptr) ? ch->string() : std::optional<Sv>{"auto"};
    ChatTools res;
    res.parallel = flg(c, "parallel_tool_calls", true);
    if (mode == "none")
        return res.choice = ToolChoice::none, res;
    S sel;
    if (!mode)
        sel = qualified_name(tool_name(object(*ch, "tool_choice"), fn_def(*ch))),
        res.choice = ToolChoice::named, res.parallel = false;
    else if (*mode == "required")
        res.choice = ToolChoice::required;
    else
        chk(*mode == "auto", "Expected tool_choice auto, none, required, or a named tool");
    for (const auto& d : defs)
        if (const auto& fn = fn_def(d);
            sel.empty() || qualified_name(tool_name(object(d, "tool"), fn)) == sel)
            res.tools.push_back(d), res.strict |= flg(fn, "strict", false);
    return chk(!res.tools.empty() || res.choice == ToolChoice::automatic,
               "tool_choice must select a supplied function tool"),
           res;
}
struct Block {
    S text;
    bool tool = false;
    Sv id;
    bool image = false;
};
struct Turn {
    Sv role;
    std::vector<Block> blocks;
    const O* src = nullptr;
    const A* tools = nullptr;
    Sv task;
};
struct Prompt {
    S text;
    std::vector<SglangTokenLiteralV2>* ranges = nullptr;
    Prompt& operator+=(Sv s) {
        return text += s, *this;
    }
    Prompt& operator+=(char c) {
        return text += c, *this;
    }
    void lit(Sv s, bool gr = false) {
        if ((ranges != nullptr) && (s.contains('<') || s.contains("｜DSML｜"))) {
            auto const add = [&](std::size_t a, std::size_t b) {
                if (a < b)
                    ranges->push_back({text.size() + a, text.size() + b});
            };
            std::size_t cur = 0;
            if (gr) {
                constexpr std::array kA{
                    "<｜ref｜>",   "<｜/ref｜>",   "<｜box｜>",     "<｜/box｜>",
                    "<｜point｜>", "<｜/point｜>", "<｜polygon｜>", "<｜/polygon｜>",
                };
                for (auto p = s.find('<'); p != Sv::npos; p = s.find('<', p + 1))
                    if (const auto* f = std::ranges::find_if(
                            kA, [&](Sv m) { return s.substr(p).starts_with(m); });
                        f != kA.end())
                        add(cur, p), cur = p + Sv(*f).size();
            }
            add(cur, s.size());
        }
        text += s;
    }
};
void put_blocks(Prompt& p, const std::vector<Block>& bs, bool gr = false) {
    for (const auto& b : bs) {
        if (&b != &bs.front())
            p += "\n\n";
        if (b.image) {
            p += image_placeholder;
            continue;
        }
        if (b.tool)
            p += "<tool_result>";
        p.lit(b.text, gr && !b.tool);
        if (b.tool)
            p += "</tool_result>";
    }
}
S plain(const V* c) {
    if ((c == nullptr) || c->is_null())
        return {};
    if (const auto s = c->string())
        return S(*s);
    const auto* is = c->array();
    chk(is != nullptr, "Expected a string or array of text blocks for content");
    S out;
    for (const auto& it : *is) {
        const auto& pt = object(it, "content block");
        if (const auto k = txt(pt, "type"); k != "text")
            throw IA("Unsupported DeepSeek-V4.1 content block: " + S(k));
        out += (&it != &is->front() ? "\n\n" : "") + S(txt(pt, "text"));
    }
    return out;
}
std::vector<Block> blocks_of(const V* c, bool tr) {
    if ((c == nullptr) || c->is_null())
        return {{"", false, {}}};
    if (const auto s = c->string())
        return {{S(*s), false, {}}};
    const auto* is = c->array();
    chk(is != nullptr, "Expected a string or array of text blocks for content");
    std::vector<Block> out;
    out.reserve(is->size());
    for (const auto& it : *is) {
        const auto& pt = object(it, "content block");
        const auto k = txt(pt, "type");
        if (k == "tool_result" && tr)
            out.emplace_back(plain(supplied(pt, "content")), true, txt(pt, "tool_use_id"));
        else if (k == "text")
            out.emplace_back(S(txt(pt, "text")), false, Sv{});
        else if (k == "image" && tr)
            out.emplace_back(S{}, false, Sv{}, true);
        else
            throw IA("Unsupported DeepSeek-V4.1 content block: " + S(k));
    }
    return out;
}
Turn make_turn(const O& m) {
    auto r = txt(m, "role");
    if (r == "developer")
        r = "system";
    const auto* cnt = supplied(m, "content");
    if (r == "tool")
        return Turn("user", {{plain(cnt), true, txt(m, "tool_call_id")}}, &m, nullptr, {});
    if (!in(r, {"system", "user", "assistant", "latest_reminder"}))
        throw IA("Unsupported DeepSeek-V4.1 role: " + S(r));
    if (const auto* b = supplied(m, "content_blocks"); r == "user" && (b != nullptr))
        cnt = b;
    return Turn(r, blocks_of(cnt, r == "user"), &m, &arr(m, "tools"), txt(m, "task"));
}
void record_call_order(const A& cs, std::map<Sv, std::size_t, std::less<>>& ord) {
    if (cs.empty())
        return;
    ord.clear();
    for (std::size_t i = 0; i < cs.size(); ++i) {
        const auto& x = object(cs[i], "tool call");
        auto id = txt(x, "id");
        if (id.empty())
            id = txt(fn_call(x), "id");
        if (!id.empty())
            ord.insert_or_assign(id, i);
    }
}
void sort_user_tool_blocks(Turn& t, const std::map<Sv, std::size_t, std::less<>>& ord) {
    std::vector<Block*> pos;
    std::vector<Block> res;
    for (auto& b : t.blocks)
        if (b.tool)
            pos.push_back(&b), res.push_back(std::move(b));
    auto idx = [&](const Block& b) {
        const auto f = ord.find(b.id);
        return f == ord.end() ? std::size_t{0} : f->second;
    };
    std::stable_sort(res.begin(), res.end(),
                     [&](const Block& a, const Block& b) { return idx(a) < idx(b); });
    for (std::size_t i = 0; i < res.size(); ++i)
        *pos[i] = std::move(res[i]);
}
void reorder_tool_blocks(std::vector<Turn>& ts) {
    std::map<Sv, std::size_t, std::less<>> ord;
    for (auto& t : ts) {
        if (t.role == "assistant")
            record_call_order(arr(*t.src, "tool_calls"), ord);
        else if (t.role == "user" && !ord.empty())
            sort_user_tool_blocks(t, ord);
    }
}
std::vector<Turn> chat_turns(const O& c, const A& tools) {
    const auto& ms = arr(c, "messages");
    chk(!ms.empty(), "Expected a nonempty messages array");
    std::vector<Turn> ts;
    ts.reserve(ms.size() + static_cast<std::size_t>(!tools.empty()));
    for (const auto& v : ms) {
        const auto& m = object(v, "message");
        auto t = make_turn(m);
        if (t.role == "user" && !ts.empty() && ts.back().role == "user" &&
            (txt(m, "role") == "tool" || ts.back().task.empty()))
            ts.back().blocks.insert(ts.back().blocks.end(),
                                    std::make_move_iterator(t.blocks.begin()),
                                    std::make_move_iterator(t.blocks.end()));
        else
            ts.push_back(std::move(t));
    }
    if (!tools.empty()) {
        if (ts.front().role != "system")
            ts.insert(ts.begin(), Turn("system", {}, nullptr, &tools, {}));
        else if (ts.front().tools->empty())
            ts.front().tools = &tools;
    }
    reorder_tool_blocks(ts);
    return ts;
}
void put_schemas(Prompt& p, const A& tools) {
    (p += "\n\n") += kToolPre;
    for (const auto& v : tools) {
        const auto& tool = object(v, "tool");
        const auto& fn = fn_call(tool);
        auto sc = fn;
        std::erase_if(sc, [](const auto& f) { return f.first == "namespace"; });
        std::ranges::find(sc, "name", &O::value_type::first)->second =
            qualified_name(tool_name(tool, fn));
        const auto* sp = (supplied(tool, "namespace") != nullptr) ? supplied(tool, "namespace")
                                                                  : supplied(fn, "namespace");
        if ((sp != nullptr) && (sp->ordered_object() != nullptr))
            if (const auto d = txt(*sp->ordered_object(), "description"); !d.empty()) {
                auto cb = S(d) + '\n' + S(txt(fn, "description"));
                if (auto const f = std::ranges::find(sc, "description", &O::value_type::first);
                    f == sc.end())
                    sc.emplace_back("description", std::move(cb));
                else
                    f->second = std::move(cb);
            }
        if (&v != &tools.front())
            p += '\n';
        p.lit(chat_template_json(std::move(sc)));
    }
    p += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke "
         "tool calls.\n";
}
O dsml_args(const V* orig) {
    if (orig == nullptr)
        return {};
    if (const auto* f = orig->ordered_object())
        return *f;
    if (const auto s = orig->string())
        try {
            auto d = parse_json(*s);
            if (const auto n = d.string())
                d = parse_json(*n);
            if (auto* f = d.ordered_object())
                return std::move(*f);
        } catch (const json::ParseError&) {
            return {{"arguments", *orig}};
        }
    return {{"arguments", *orig}};
}
void put_calls(Prompt& p, const A& calls) {
    (p += "\n\n") += calls_open;
    for (const auto& v : calls) {
        const auto& c = object(v, "assistant tool call");
        const auto& fn = fn_call(c);
        ((p += '\n') += invoke_open) += " name=\"", p.lit(qualified_name(tool_name(c, fn))),
            p += "\">\n";
        const auto args = dsml_args(supplied(fn, "arguments"));
        for (const auto& [nm, a] : args) {
            chk(!nm.contains('"'), "DSML parameter names cannot contain a quote");
            if (&a != &args.front().second)
                p += '\n';
            const auto s = a.string();
            (p += param_open) += " name=\"", p.lit(nm),
                p += s ? R"(" string="true">)" : R"(" string="false">)",
                p.lit(s ? S(*s) : chat_template_json(a)), p += param_close;
        }
        (p += '\n') += invoke_close;
    }
    (p += '\n') += calls_close;
}
void put_turn(Prompt& p, const Turn& t, std::size_t idx, bool rsn, bool cont) {
    if (t.role == "system") {
        if (idx != 0)
            p += kSys;
        put_blocks(p, t.blocks);
        if (!t.tools->empty())
            put_schemas(p, *t.tools);
        if (const auto* sc = (t.src != nullptr) ? supplied(*t.src, "response_format") : nullptr)
            p += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to "
                 "reply:\n",
                p.lit(chat_template_json(*sc));
    } else if (t.role == "user" || t.role == "latest_reminder") {
        p += t.role == "user" ? kUser : kRem, put_blocks(p, t.blocks);
    } else {
        Sv th = txt(*t.src, "thinking");
        if (supplied(*t.src, "reasoning") != nullptr)
            th = txt(*t.src, "reasoning");
        else if (supplied(*t.src, "reasoning_content") != nullptr)
            th = txt(*t.src, "reasoning_content");
        if (rsn)
            p.lit(th, true), p += think_close;
        put_blocks(p, t.blocks, true);
        if (const auto& cs = arr(*t.src, "tool_calls"); !cs.empty())
            put_calls(p, cs);
        if (!cont && !flg(*t.src, "wo_eos", false))
            p += eos;
    }
}
int last_user_turn(const std::vector<Turn>& ts) {
    for (auto r = ts.size(); r > 0; --r) {
        const auto i = r - 1;
        const auto& t = ts[i];
        const bool non_tool_user =
            t.role == "user" &&
            (t.blocks.empty() ||
             std::ranges::any_of(t.blocks, [](const auto& b) { return !b.tool; }));
        if ((t.role == "system" && i > 0) || non_tool_user)
            return static_cast<int>(i);
    }
    return -1;
}
struct TurnOpt {
    bool th = false;
    bool drop = false;
    bool gen = false;
    bool cont = false;
    int lu = -1;
};
void append_turn_suffix(Prompt& p, const Turn& t, std::size_t i, bool last, TurnOpt o,
                        std::size_t* ret) {
    if (!t.task.empty()) {
        if (!in(t.task, {"action", "query", "authority", "domain", "title", "read_url"}))
            throw IA("Invalid DeepSeek-V4.1 task: " + S(t.task));
        if (t.task == "action")
            (p += kAsst) += o.th ? think_open : think_close;
        ((p += "<｜") += t.task) += "｜>";
    } else if ((!last || o.gen) && (t.role == "user" || (t.role == "system" && i > 0))) {
        if (last && (ret != nullptr))
            *ret = p.text.size();
        (p += kAsst) +=
            (o.th && (!o.drop || static_cast<int>(i) >= o.lu)) ? think_open : think_close;
    }
}
S render_body(SglangStringV1 text, int32_t in_kind, const SglangModelToolsV2* tools,
              std::size_t* ret, std::vector<SglangTokenLiteralV2>* lits) {
    chk(in_kind >= SGLANG_MODEL_CHAT_TEMPLATE_V2 && in_kind <= SGLANG_MODEL_CHAT_OPENAI_RAW_V2,
        "Invalid model chat input");
    if (ret != nullptr)
        *ret = 0;
    if (lits != nullptr)
        lits->clear();
    const auto src = parse_json(view(text));
    const auto& chat = object(src, "chat request");
    V sel(A{});
    if (tools == nullptr)
        sel = V(pick_tools(chat).tools);
    else if (tools->tools_json.size != 0)
        sel = parse_json(view(tools->tools_json));
    const auto* defs = sel.array();
    chk(defs != nullptr, "Expected an array of selected function tools");
    const bool th = think_on(chat);
    const int bg = budget(chat);
    const bool gen = flg(chat, "add_generation_prompt", in_kind != SGLANG_MODEL_CHAT_TEMPLATE_V2);
    const bool cont = flg(chat, "continue_final_message", false);
    auto ts = chat_turns(chat, *defs);
    chk(!cont || (ts.back().role == "assistant" && !flg(chat, "add_generation_prompt", false)),
        "continue_final_message requires a final assistant message without add_generation_prompt");
    const bool drop =
        flg(chat, "drop_thinking", true) && std::ranges::none_of(ts, [](const auto& t) {
            return t.tools != nullptr && !t.tools->empty();
        });
    const int lu = last_user_turn(ts);
    const TurnOpt opt{th, drop, gen, cont, lu};
    Prompt p(S(kBos), lits);
    if (th || ts.front().role == "system")
        p += kSys;
    if (th)
        p += "Reasoning Effort: " + std::to_string(bg) +
             " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    for (std::size_t i = 0; i < ts.size(); ++i) {
        const auto& t = ts[i];
        const bool last = i + 1 == ts.size();
        const bool rsn =
            th && (!drop || static_cast<int>(i) > lu) && (i == 0 || ts[i - 1].task.empty());
        put_turn(p, t, i, rsn, last && cont);
        if (last || ts[i + 1].role == "assistant" || ts[i + 1].role == "latest_reminder")
            append_turn_suffix(p, t, i, last, opt, ret);
    }
    return std::move(p.text);
}
constexpr auto guard = [](SglangErrorV1* err, auto&& fn) noexcept -> int32_t {
    try {
        return delivered(err, fn());
    } catch (const std::exception&) {
        return current_exception(err);
    }
};
}
SglangStringV1 bytes(Sv text) noexcept {
    return SglangStringV1(text.data(), text.size());
}
Sv view(SglangStringV1 value) noexcept {
    return value.size == 0 ? Sv{} : Sv(value.data, value.size);
}
Value parse_json(Sv text) {
    return json::parse(text, json::ordered_last_key_wins);
}
const OrderedObject& object(const Value& v, Sv field) {
    if (const auto* r = v.ordered_object())
        return *r;
    throw IA("Expected an object for " + S(field));
}
const Value* supplied(const OrderedObject& v, Sv key) {
    const auto* f = json::get(v, key);
    return (f != nullptr) && !f->is_null() ? f : nullptr;
}
ToolName split_name(Sv name, Sv space) {
    if (const auto s = name.find("::"); s != Sv::npos) {
        const auto p = name.substr(0, s);
        chk(!p.empty() && (space.empty() || space == p), "Conflicting tool namespaces");
        space = p, name.remove_prefix(s + 2);
    }
    return chk(!name.empty() && !name.contains("::") && !space.contains("::") &&
                   !name.contains('"') && !space.contains('"'),
               "Invalid DSML tool name"),
           ToolName{space, name};
}
S qualified_name(ToolName n) {
    return n.space.empty() ? S(n.name) : S(n.space) + "::" + S(n.name);
}
ToolName tool_name(const OrderedObject& call, const OrderedObject& fn) {
    const auto* sp = (supplied(call, "namespace") != nullptr) ? supplied(call, "namespace")
                                                              : supplied(fn, "namespace");
    Sv space;
    if (sp != nullptr)
        space =
            sp->string().has_value() ? *sp->string() : txt(object(*sp, "tool namespace"), "name");
    return split_name(txt(fn, "name"), space);
}
int status(SglangErrorV1* err, int code, Sv msg) noexcept {
    if (err != nullptr) {
        const auto n = std::min(msg.size(), sizeof(err->message) - 1);
        msg.copy(err->message, n), err->message[n] = '\0';
    }
    return code;
}
int delivered(SglangErrorV1* err, int r) noexcept {
    return r == 0 ? SGLANG_MODEL_V2_OK
                  : status(err, SGLANG_MODEL_V2_ERROR, "Model output receiver failed");
}
int current_exception(SglangErrorV1* err) noexcept {
    try {
        throw;
    } catch (const json::ParseError& e) {
        return status(err, SGLANG_MODEL_V2_INVALID, e.what());
    } catch (const IA& e) {
        return status(err, SGLANG_MODEL_V2_INVALID, e.what());
    } catch (const std::length_error& e) {
        return status(err, SGLANG_MODEL_V2_LENGTH, e.what());
    } catch (const std::exception& e) {
        return status(err, SGLANG_MODEL_V2_ERROR, e.what());
    }
}
int32_t normalize_chat([[maybe_unused]] const void* m, SglangStringV1 text,
                       SglangModelChatSinkV2 sink, void* out, SglangErrorV1* err) {
    if (sink == nullptr)
        return status(err, SGLANG_MODEL_V2_INVALID, "Missing chat sink");
    return guard(err, [&] {
        auto v = parse_json(view(text));
        object(v, "chat request");
        auto c = std::move(*v.ordered_object());
        if (const auto* ex = supplied(c, "chat_template_kwargs"))
            for (const auto& [k, opt] : object(*ex, "chat_template_kwargs")) {
                if (is_chat_template_option(nullptr, bytes(k)) == 0 || k == "chat_template_kwargs")
                    throw IA("Unsupported chat_template_kwargs option: " + k);
                if (const auto f = std::ranges::find(c, k, &O::value_type::first); f == c.end())
                    c.emplace_back(k, opt);
                else
                    f->second = opt;
            }
        return sink(out, SGLANG_MODEL_CHANNEL_TEXT, bytes(model_json(c)), nullptr, 0, nullptr);
    });
}
int32_t is_chat_template_option([[maybe_unused]] const void* m, SglangStringV1 key) {
    return static_cast<int32_t>(in(view(key), {
                                                  "thinking_mode",
                                                  "enable_thinking",
                                                  "drop_thinking",
                                                  "reasoning_effort",
                                                  "chat_template_kwargs",
                                                  "continue_final_message",
                                                  "thinking",
                                              }));
}
int32_t select_chat_tools([[maybe_unused]] const void* m, SglangStringV1 text,
                          SglangModelChatSinkV2 sink, void* out, SglangModelChatResultV2* result,
                          SglangErrorV1* err) {
    if (sink == nullptr)
        return status(err, SGLANG_MODEL_V2_INVALID, "Missing chat sink");
    return guard(err, [&] {
        const auto src = parse_json(view(text));
        const auto tl = pick_tools(object(src, "chat request"));
        if (result != nullptr) {
            result->output_options.tools = {
                {},
                static_cast<int32_t>(tl.choice),
                static_cast<int32_t>(tl.parallel),
                static_cast<int32_t>(tl.strict),
            };
        }
        const auto wire = model_json(tl.tools);
        return sink(out, SGLANG_MODEL_CHANNEL_TOOLS, bytes(wire), nullptr, 0, nullptr);
    });
}
int32_t render_chat([[maybe_unused]] const void* model, const SglangModelChatOpV2* req,
                    SglangModelChatSinkV2 sink, void* output, SglangModelChatResultV2* result,
                    SglangErrorV1* error) {
    if (req == nullptr || sink == nullptr)
        return status(error, SGLANG_MODEL_V2_INVALID, "Invalid render_chat request");
    return guard(error, [&] {
        const SglangModelToolsV2* tl =
            (req->flags & SGLANG_MODEL_CHAT_FLAG_HAS_TOOLS) != 0U ? &req->tools : nullptr;
        std::size_t ret = 0;
        std::size_t* ret_ptr =
            (req->flags & SGLANG_MODEL_CHAT_FLAG_WITH_RETENTION) != 0U && result != nullptr
                ? &ret
                : nullptr;
        if ((req->flags & SGLANG_MODEL_CHAT_FLAG_WITH_LITERALS) != 0U) {
            std::vector<SglangTokenLiteralV2> ls;
            const auto p = render_body(req->primary, req->mode, tl, ret_ptr, &ls);
            if (ret_ptr != nullptr)
                result->retention_end = ret;
            return sink(output, SGLANG_MODEL_CHANNEL_TEXT, bytes(p), ls.data(), ls.size(), nullptr);
        }
        const auto p = render_body(req->primary, req->mode, tl, ret_ptr, nullptr);
        if (ret_ptr != nullptr)
            result->retention_end = ret;
        return sink(output, SGLANG_MODEL_CHANNEL_TEXT, bytes(p), nullptr, 0, nullptr);
    });
}
int32_t prepare_output([[maybe_unused]] const void* model, const SglangModelChatOpV2* req,
                       SglangModelChatSinkV2 sink, void* output, SglangModelChatResultV2* result,
                       SglangErrorV1* error) {
    if (req == nullptr || result == nullptr)
        return status(error, SGLANG_MODEL_V2_INVALID, "Invalid prepare_output request");
    *result = {};
    return guard(error, [&] {
        const auto src = parse_json(view(req->primary));
        const auto& c = object(src, "chat request");
        chk(req->tools.choice != SGLANG_MODEL_TOOLS_REQUIRED_V2 &&
                req->tools.choice != SGLANG_MODEL_TOOLS_NAMED_V2 && req->tools.strict == 0,
            "DeepSeek-V4.1 supports tool_choice auto and none with non-strict function tools");
        const auto pr = view(req->secondary);
        const bool ot = think_on(c) && ((flg(c, "add_generation_prompt", true) &&
                                         !flg(c, "continue_final_message", false) &&
                                         pr.ends_with("<｜Assistant｜><think>")) ||
                                        pr.ends_with("<｜Assistant｜><think><｜action｜>"));
        result->output_options = {
            {{}, req->tools.choice, req->tools.parallel, req->tools.strict},
            static_cast<int32_t>(flg(c, "separate_reasoning", true)),
            static_cast<int32_t>(flg(c, "stream_reasoning", true)),
            static_cast<int32_t>(ot),
            0,
        };
        if (sink != nullptr && req->tools.tools_json.size != 0)
            return sink(output, SGLANG_MODEL_CHANNEL_TOOLS, req->tools.tools_json, nullptr, 0,
                        nullptr);
        return 0;
    });
}
}
