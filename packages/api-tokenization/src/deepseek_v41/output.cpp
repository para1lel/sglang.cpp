#include "sglang/api_protocols/detail/deepseek_v41_chat.h"

#include <algorithm>
#include <memory>
#include <set>
#include <stdexcept>

namespace sglang::deepseek_v41 {
namespace {

constexpr std::string_view calls_prefix = "\n\n<｜DSML｜ calls>";
constexpr std::string_view alternate_open = "<｜DSML｜ tool_calls>";
constexpr std::string_view alternate_prefix = "\n\n<｜DSML｜ tool_calls>";
constexpr std::string_view invoke_prefix = "<｜DSML｜ invoke name=\"";
constexpr std::string_view direct_prefix = "\n\n<｜DSML｜ invoke name=\"";

struct NamedTool {
    std::string name;
    std::size_t index;
};

std::vector<NamedTool> read_tools(SglangStringV1 definitions) {
    if (definitions.size == 0) {
        return {};
    }
    const auto source = parse_json(view(definitions));
    const auto* schemas = source.array();
    if (schemas == nullptr) {
        throw std::invalid_argument("Expected a list of function tools");
    }
    std::vector<NamedTool> names;
    names.reserve(schemas->size());
    for (std::size_t i = 0; i < schemas->size(); ++i) {
        const auto& tool = object((*schemas)[i], "function tool");
        const auto* function = supplied(tool, "function");
        if (function == nullptr) {
            throw std::invalid_argument("Expected a function tool definition");
        }
        auto name = qualified_name(tool_name(tool, object(*function, "function tool")));
        names.push_back({std::move(name), i});
    }
    return names;
}

struct Receiver {
    SglangModelEventSinkV1 sink;
    void* context;

    bool emit(int32_t kind, std::string_view text, std::size_t index = 0,
              std::string_view name = std::string_view{}) const {
        const SglangModelEventV1 event{kind, bytes(text), index, bytes(name)};
        return sink(context, &event) == 0;
    }
};

bool take(std::string_view& text, std::string_view prefix) {
    if (!text.starts_with(prefix)) {
        return false;
    }
    text.remove_prefix(prefix.size());
    return true;
}

std::optional<std::string_view> take_until(std::string_view& text, std::string_view delimiter) {
    const auto end = text.find(delimiter);
    if (end == std::string_view::npos) {
        return std::nullopt;
    }
    const auto result = text.substr(0, end);
    text.remove_prefix(end + delimiter.size());
    return result;
}

std::optional<std::string_view> take_name(std::string_view& text) {
    return take(text, " name=\"") ? take_until(text, "\"") : std::nullopt;
}

bool json_argument(std::string_view value) {
    try {
        static_cast<void>(parse_json(value));
        return true;
    } catch (const json::ParseError&) {
        return false;
    }
}

bool append_parameter(std::string_view& text, std::set<std::string_view>& names,
                      std::string& json) {
    const auto name = take_name(text);
    if (!name || !names.insert(*name).second || !take(text, " string=\"")) {
        return false;
    }
    const bool is_string = take(text, "true\">");
    if (!is_string && !take(text, "false\">")) {
        return false;
    }
    const auto value = take_until(text, param_close);
    if (!value || !take(text, "\n") || (!is_string && !json_argument(*value))) {
        return false;
    }
    if (json.size() > 1) {
        json += ", ";
    }
    json::append_quoted(json, *name, true);
    json += ": ";
    if (is_string) {
        json::append_quoted(json, *value, true);
    } else {
        json += *value;
    }
    return true;
}

struct Invocation {
    std::string_view name;
    std::string arguments;
};

std::optional<Invocation> decode_invoke(std::string_view text) {
    const auto name = take_name(text);
    if (!name || !take(text, ">\n")) {
        return std::nullopt;
    }
    std::string arguments{"{"};
    std::set<std::string_view> names;
    while (take(text, param_open)) {
        if (!append_parameter(text, names, arguments)) {
            return std::nullopt;
        }
    }
    if (!text.empty() && text != "\n") {
        return std::nullopt;
    }
    arguments += '}';
    return Invocation{*name, std::move(arguments)};
}

std::size_t partial_marker(std::string_view text, std::string_view marker) {
    auto length = std::min(text.size(), marker.size() - 1);
    while (length != 0 && !marker.starts_with(text.substr(text.size() - length))) {
        --length;
    }
    return length;
}

struct ToolStart {
    std::size_t begin = std::string::npos;
    std::size_t consume = 0;
};

ToolStart tool_start(std::string_view text) {
    auto result = ToolStart{};
    for (const auto marker : {calls_open, alternate_open, invoke_prefix}) {
        const auto start = text.find(marker);
        if (start < result.begin) {
            result = {start, marker == invoke_prefix ? start : start + marker.size()};
        }
    }
    if (result.begin != std::string::npos && result.begin >= 2 &&
        text.substr(result.begin - 2, 2) == "\n\n") {
        result.begin -= 2;
    }
    return result;
}

std::size_t partial_tool_start(std::string_view text) {
    return std::max({
        partial_marker(text, calls_open),
        partial_marker(text, alternate_open),
        partial_marker(text, invoke_prefix),
        partial_marker(text, calls_prefix),
        partial_marker(text, alternate_prefix),
        partial_marker(text, direct_prefix),
    });
}

class Parser {
  public:
    Parser(std::vector<NamedTool> tools, bool recognize_tools, bool separate, bool stream,
           bool open_think, bool parallel, bool schema_indices);
    bool push(std::string_view text, const Receiver& receiver);
    bool finish(const Receiver& receiver);
    std::size_t calls() const noexcept;

  private:
    enum class Phase { reasoning, text, calls, after_calls };
    struct ContentBoundary {
        std::size_t begin;
        std::size_t consume;
        Phase next;
    };
    ContentBoundary content_boundary() const;
    std::size_t partial_content_marker() const;
    bool reasoning(const Receiver& receiver);
    bool content(const Receiver& receiver);
    bool emit_content(std::size_t size, const Receiver& receiver);
    bool tools(const Receiver& receiver);
    bool emit_reasoning(std::string_view text, const Receiver& receiver);
    bool flush_reasoning(const Receiver& receiver);
    bool emit_call(const Invocation& call, const Receiver& receiver);
    std::optional<std::size_t> tool_index(ToolName name) const;

    std::string pending_;
    std::string buffered_reasoning_;
    std::vector<NamedTool> tools_;
    bool recognize_tools_;
    bool separate_;
    bool stream_;
    bool parallel_;
    bool schema_indices_;
    Phase phase_;
    std::size_t calls_ = 0;
    std::size_t invoke_search_ = 0;
};

Parser::Parser(std::vector<NamedTool> tools, bool recognize_tools, bool separate, bool stream,
               bool open_think, bool parallel, bool schema_indices)
    : tools_(std::move(tools)), recognize_tools_(recognize_tools), separate_(separate),
      stream_(stream), parallel_(parallel), schema_indices_(schema_indices),
      phase_(open_think ? Phase::reasoning : Phase::text) {
}

bool Parser::emit_reasoning(std::string_view text, const Receiver& receiver) {
    if (text.empty()) {
        return true;
    }
    if (!separate_) {
        return receiver.emit(SGLANG_MODEL_CONTENT, text);
    }
    if (stream_) {
        return receiver.emit(SGLANG_MODEL_REASONING, text);
    }
    buffered_reasoning_ += text;
    return true;
}

bool Parser::flush_reasoning(const Receiver& receiver) {
    if (!buffered_reasoning_.empty() &&
        !receiver.emit(SGLANG_MODEL_REASONING, buffered_reasoning_)) {
        return false;
    }
    buffered_reasoning_.clear();
    return true;
}

bool Parser::reasoning(const Receiver& receiver) {
    while (true) {
        const auto end = pending_.find(think_close);
        const auto duplicate = pending_.find(think_open);
        const auto tool = recognize_tools_ ? tool_start(pending_) : ToolStart{};
        if (duplicate < std::min(end, tool.begin)) {
            if (!emit_reasoning(std::string_view(pending_).substr(0, duplicate), receiver)) {
                return false;
            }
            pending_.erase(0, duplicate + think_open.size());
            continue;
        }
        const auto stop = std::min(end, tool.begin);
        if (stop == std::string::npos) {
            auto keep = std::max(partial_marker(pending_, think_close),
                                 partial_marker(pending_, think_open));
            if (recognize_tools_) {
                keep = std::max(keep, partial_tool_start(pending_));
            }
            const auto size = pending_.size() - keep;
            const bool ok = emit_reasoning(std::string_view(pending_).substr(0, size), receiver);
            pending_.erase(0, size);
            return ok;
        }
        if (!emit_reasoning(std::string_view(pending_).substr(0, stop), receiver)) {
            return false;
        }
        if (end == stop && !separate_ && !receiver.emit(SGLANG_MODEL_CONTENT, think_close)) {
            return false;
        }
        if (!flush_reasoning(receiver)) {
            return false;
        }
        pending_.erase(0, end == stop ? end + think_close.size() : tool.consume);
        phase_ = end == stop ? Phase::text : Phase::calls;
        return true;
    }
}

bool Parser::emit_content(std::size_t size, const Receiver& receiver) {
    return size == 0 ||
           receiver.emit(SGLANG_MODEL_CONTENT, std::string_view(pending_).substr(0, size));
}

Parser::ContentBoundary Parser::content_boundary() const {
    const auto tool = recognize_tools_ ? tool_start(pending_) : ToolStart{};
    const auto eos_at = pending_.find(eos);
    const auto begin_think = separate_ ? pending_.find(think_open) : std::string::npos;
    const auto end_think = separate_ ? pending_.find(think_close) : std::string::npos;
    const auto stop = std::min({tool.begin, eos_at, begin_think, end_think});
    if (stop == std::string::npos) {
        return {stop, 0, Phase::text};
    }
    if (stop == eos_at) {
        return {stop, stop + eos.size(), Phase::after_calls};
    }
    if (stop == begin_think) {
        return {stop, stop + think_open.size(), Phase::reasoning};
    }
    if (stop == end_think) {
        return {stop, stop + think_close.size(), Phase::text};
    }
    return {stop, tool.consume, Phase::calls};
}

std::size_t Parser::partial_content_marker() const {
    return std::max({
        partial_marker(pending_, eos),
        recognize_tools_ ? partial_tool_start(pending_) : 0,
        separate_ ? partial_marker(pending_, think_open) : 0,
        separate_ ? partial_marker(pending_, think_close) : 0,
    });
}

bool Parser::content(const Receiver& receiver) {
    while (phase_ == Phase::text) {
        const auto boundary = content_boundary();
        if (boundary.begin == std::string::npos) {
            const auto size = pending_.size() - partial_content_marker();
            const bool ok = emit_content(size, receiver);
            pending_.erase(0, size);
            return ok;
        }
        if (!emit_content(boundary.begin, receiver)) {
            return false;
        }
        pending_.erase(0, boundary.consume);
        phase_ = boundary.next;
    }
    return true;
}

std::optional<std::size_t> Parser::tool_index(ToolName name) const {
    if (tools_.empty()) {
        return schema_indices_ ? std::optional<std::size_t>{calls_} : std::nullopt;
    }
    const auto qualified = qualified_name(name);
    const auto found = std::ranges::find(tools_, qualified, &NamedTool::name);
    if (found == tools_.end()) {
        return std::nullopt;
    }
    return schema_indices_ ? found->index : calls_;
}

bool Parser::emit_call(const Invocation& call, const Receiver& receiver) {
    if (!parallel_ && calls_ != 0) {
        return true;
    }
    ToolName split;
    try {
        split = split_name(call.name);
    } catch (const std::invalid_argument&) {
        return true;
    }
    const auto index = tool_index(split);
    if (!index) {
        return true;
    }
    const auto name = schema_indices_ ? split.name : call.name;
    if (!receiver.emit(SGLANG_MODEL_TOOL_CALL, call.arguments, *index, name)) {
        return false;
    }
    ++calls_;
    return true;
}

bool Parser::tools(const Receiver& receiver) {
    while (!pending_.empty()) {
        const auto newline = pending_.starts_with('\n') ? std::size_t{1} : 0;
        const auto body = std::string_view(pending_).substr(newline);
        if (body.starts_with(calls_close)) {
            pending_.erase(0, newline + calls_close.size());
            phase_ = Phase::after_calls;
            return true;
        }
        if (invoke_open.starts_with(body) || calls_close.starts_with(body)) {
            return true;
        }
        if (!body.starts_with(invoke_open)) {
            phase_ = Phase::after_calls;
            return true;
        }
        const auto body_start = newline + invoke_open.size();
        const auto search = std::max(body_start, invoke_search_);
        const auto invoke_end = pending_.find(invoke_close, search);
        const auto wrapper_end = pending_.find(calls_close, search);
        const auto end = std::min(invoke_end, wrapper_end);
        if (end == std::string::npos) {
            const auto overlap = std::max(invoke_close.size(), calls_close.size());
            invoke_search_ = pending_.size() > overlap ? pending_.size() - overlap : 0;
            return true;
        }
        const auto invocation =
            decode_invoke(std::string_view(pending_).substr(body_start, end - body_start));
        if (invocation && !emit_call(*invocation, receiver)) {
            return false;
        }
        if (end == wrapper_end) {
            pending_.erase(0, wrapper_end + calls_close.size());
            phase_ = Phase::after_calls;
            return true;
        }
        pending_.erase(0, invoke_end + invoke_close.size());
        invoke_search_ = 0;
    }
    return true;
}

bool Parser::push(std::string_view text, const Receiver& receiver) {
    pending_ += text;
    while (true) {
        const auto before = phase_;
        bool ok = true;
        switch (phase_) {
        case Phase::reasoning:
            ok = reasoning(receiver);
            break;
        case Phase::text:
            ok = content(receiver);
            break;
        case Phase::calls:
            ok = tools(receiver);
            break;
        case Phase::after_calls:
            pending_.clear();
            return true;
        }
        if (!ok || before == phase_) {
            return ok;
        }
    }
}

bool Parser::finish(const Receiver& receiver) {
    if (phase_ == Phase::reasoning) {
        if (!emit_reasoning(pending_, receiver)) {
            return false;
        }
        return flush_reasoning(receiver);
    }
    return phase_ != Phase::text || pending_.empty() ||
           receiver.emit(SGLANG_MODEL_CONTENT, pending_);
}

std::size_t Parser::calls() const noexcept {
    return calls_;
}

}

int parser_create([[maybe_unused]] const void* model, const SglangModelOutputOptionsV1* options,
                  SglangModelParserV1** output, SglangErrorV1* error) {
    *output = nullptr;
    try {
        auto tools = read_tools(options->tools.tools);
        const bool parse_tools = !tools.empty();
        auto parser = std::make_unique<Parser>(
            std::move(tools), parse_tools, options->separate_reasoning != 0,
            options->stream_reasoning != 0, options->prompt_has_open_think != 0,
            options->tools.parallel != 0, false);
        *output = reinterpret_cast<SglangModelParserV1*>(parser.release());
        return SGLANG_MODEL_OK;
    } catch (const std::exception&) {
        return current_exception(error);
    }
}

int parser_push(SglangModelParserV1* opaque, SglangStringV1 text, SglangModelEventSinkV1 sink,
                void* context, SglangErrorV1* error) {
    try {
        auto& parser = *reinterpret_cast<Parser*>(opaque);
        return delivered(error, parser.push(view(text), {sink, context}) ? 0 : 1);
    } catch (const std::exception&) {
        return current_exception(error);
    }
}

int parser_finish(SglangModelParserV1* opaque, int32_t end, SglangModelEventSinkV1 sink,
                  void* context, SglangErrorV1* error) {
    if (end == SGLANG_MODEL_PARSER_CANCEL) {
        return SGLANG_MODEL_OK;
    }
    try {
        auto& parser = *reinterpret_cast<Parser*>(opaque);
        return delivered(error, parser.finish({sink, context}) ? 0 : 1);
    } catch (const std::exception&) {
        return current_exception(error);
    }
}

size_t parser_calls(const SglangModelParserV1* opaque) {
    return reinterpret_cast<const Parser*>(opaque)->calls();
}

void parser_release(SglangModelParserV1* opaque) {
    delete reinterpret_cast<Parser*>(opaque);
}

int separate_reasoning([[maybe_unused]] const void* model, SglangStringV1 text,
                       const SglangStringV1 name, const SglangModelReasoningSinksV1* sinks,
                       SglangErrorV1* error) {
    if (view(name) != parser_name) {
        return status(error, SGLANG_MODEL_INVALID);
    }
    auto content = view(text);
    const bool explicit_open = take(content, think_open);
    auto reasoning = take_until(content, think_close);
    if (explicit_open && !reasoning) {
        reasoning = std::exchange(content, {});
    }
    if (content.ends_with(eos)) {
        content.remove_suffix(eos.size());
    }
    const auto result = sinks->reasoning(sinks->context, bytes(reasoning.value_or("")));
    return delivered(error, result == 0 ? sinks->content(sinks->context, bytes(content)) : result);
}

int parse_tool_calls([[maybe_unused]] const void* model, const SglangModelToolParseV1* request,
                     SglangModelEventSinkV1 sink, void* context, SglangErrorV1* error) {
    if (view(request->parser) != parser_name) {
        return status(error, SGLANG_MODEL_INVALID);
    }
    try {
        Parser parser(read_tools(request->tools), true, false, true, false, true, true);
        const Receiver receiver{sink, context};
        const bool ok = receiver.emit(SGLANG_MODEL_CONTENT, {}) &&
                        parser.push(view(request->text), receiver) && parser.finish(receiver);
        return delivered(error, ok ? 0 : 1);
    } catch (const std::exception&) {
        return current_exception(error);
    }
}

}
