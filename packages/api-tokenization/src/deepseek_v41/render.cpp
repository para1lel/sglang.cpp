#include "sglang/api_protocols/detail/deepseek_v41_chat.h"
#include "sglang/api_protocols/detail/deepseek_v41_media.h"

#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>

namespace sglang::deepseek_v41 {
namespace {

constexpr std::string_view tool_preamble =
    "## Tools\n\n"
    "You have access to a set of tools to help answer the user's question. You can invoke tools "
    "by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
    "<｜DSML｜ calls>\n"
    "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
    "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">"
    "$PARAMETER_VALUE</｜DSML｜ parameter>\n"
    "...\n"
    "</｜DSML｜ invoke>\n"
    "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n"
    "...\n"
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>\n\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other types "
    "(numbers, booleans, arrays, objects), pass the value in JSON format and set "
    "`string=\"false\"`.\n\n"
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning "
    "inside <think>...</think> BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n\n"
    "### Available Tool Schemas\n\n";
constexpr std::string_view system_marker = "<｜System｜>";
constexpr std::string_view user_marker = "<｜User｜>";
constexpr std::string_view reminder_marker = "<｜latest_reminder｜>";

struct Block {
    std::string text;
    bool tool = false;
    std::string_view id;
    bool image = false;
};

struct Turn {
    std::string_view role;
    std::vector<Block> blocks;
    const OrderedObject* source;
    const Array* tools;
    std::string_view task;
};

struct Prompt {
    std::string text;
    std::vector<SglangModelLiteralV1>* ranges = nullptr;

    void operator+=(std::string_view chunk) {
        text += chunk;
    }

    void operator+=(char chunk) {
        text += chunk;
    }

    void literal(std::string_view chunk, bool grounding = false) {
        if (ranges != nullptr && (chunk.contains('<') || chunk.contains("｜DSML｜"))) {
            const auto add_range = [&](std::size_t start, std::size_t end) {
                if (start < end) {
                    ranges->push_back({text.size() + start, text.size() + end});
                }
            };
            std::size_t cursor = 0;
            if (grounding) {
                constexpr std::array allowed{
                    "<｜ref｜>",   "<｜/ref｜>",   "<｜box｜>",     "<｜/box｜>",
                    "<｜point｜>", "<｜/point｜>", "<｜polygon｜>", "<｜/polygon｜>",
                };
                for (auto offset = chunk.find('<'); offset != std::string_view::npos;
                     offset = chunk.find('<', offset + 1)) {
                    const auto* const found =
                        std::ranges::find_if(allowed, [&](std::string_view marker) {
                            return chunk.substr(offset).starts_with(marker);
                        });
                    if (found != allowed.end()) {
                        add_range(cursor, offset);
                        cursor = offset + std::string_view(*found).size();
                    }
                }
            }
            add_range(cursor, chunk.size());
        }
        text += chunk;
    }
};

void append_blocks(Prompt& prompt, const std::vector<Block>& blocks, bool grounding = false) {
    for (const auto& block : blocks) {
        if (&block != &blocks.front()) {
            prompt += "\n\n";
        }
        if (block.image) {
            prompt += image_placeholder;
            continue;
        }
        if (block.tool) {
            prompt += "<tool_result>";
        }
        prompt.literal(block.text, grounding && !block.tool);
        if (block.tool) {
            prompt += "</tool_result>";
        }
    }
}

std::string plain_tool_result(const Value* content) {
    if (content == nullptr || content->is_null()) {
        return {};
    }
    if (const auto text = content->string()) {
        return std::string(*text);
    }
    const auto* items = content->array();
    if (items == nullptr) {
        throw std::invalid_argument("Expected a string or array of text blocks for content");
    }
    std::string result;
    for (const auto& item : *items) {
        const auto& part = object(item, "content block");
        const auto kind = text_option(part, "type");
        if (kind != "text") {
            throw std::invalid_argument("Unsupported DeepSeek-V4.1 content block: " +
                                        std::string(kind));
        }
        if (&item != &items->front()) {
            result += "\n\n";
        }
        result += text_option(part, "text");
    }
    return result;
}

std::vector<Block> text_blocks(const Value* content, bool tool_results) {
    if (content == nullptr || content->is_null()) {
        return {{"", false, {}}};
    }
    if (const auto text = content->string()) {
        return {{std::string(*text), false, {}}};
    }
    const auto* items = content->array();
    if (items == nullptr) {
        throw std::invalid_argument("Expected a string or array of text blocks for content");
    }
    std::vector<Block> blocks;
    blocks.reserve(items->size());
    for (const auto& item : *items) {
        const auto& part = object(item, "content block");
        const auto kind = text_option(part, "type");
        if (kind == "tool_result" && tool_results) {
            blocks.push_back({
                plain_tool_result(supplied(part, "content")),
                true,
                text_option(part, "tool_use_id"),
            });
        } else if (kind == "text") {
            const auto text = text_option(part, "text");
            blocks.push_back({std::string(text), false, {}});
        } else if (kind == "image" && tool_results) {
            blocks.push_back({{}, false, {}, true});
        } else {
            throw std::invalid_argument("Unsupported DeepSeek-V4.1 content block: " +
                                        std::string(kind));
        }
    }
    return blocks;
}

Turn message_turn(const OrderedObject& message) {
    auto role = text_option(message, "role");
    if (role == "developer") {
        role = "system";
    }
    const auto* content = supplied(message, "content");
    if (role == "tool") {
        return {
            "user",   {{plain_tool_result(content), true, text_option(message, "tool_call_id")}},
            &message, nullptr,
            {},
        };
    }
    if (role != "system" && role != "user" && role != "assistant" && role != "latest_reminder") {
        throw std::invalid_argument("Unsupported DeepSeek-V4.1 role: " + std::string(role));
    }
    if (const auto* blocks = supplied(message, "content_blocks");
        role == "user" && blocks != nullptr) {
        content = blocks;
    }
    const auto& tools = array_option(message, "tools");
    return {
        role, text_blocks(content, role == "user"), &message, &tools, text_option(message, "task"),
    };
}

const OrderedObject& function_call(const OrderedObject& call) {
    const auto* function = supplied(call, "function");
    if (function == nullptr) {
        throw std::invalid_argument("Expected a function in assistant tool_calls");
    }
    return object(*function, "tool call function");
}

using ToolOrder = std::map<std::string_view, std::size_t, std::less<>>;

void read_tool_order(const Array& calls, ToolOrder& order) {
    if (calls.empty()) {
        return;
    }
    order.clear();
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const auto& call = object(calls[i], "tool call");
        auto id = text_option(call, "id");
        if (id.empty()) {
            id = text_option(function_call(call), "id");
        }
        if (!id.empty()) {
            order.insert_or_assign(id, i);
        }
    }
}

void reorder_tool_blocks(std::vector<Block>& blocks, const ToolOrder& order) {
    std::vector<Block*> positions;
    std::vector<Block> results;
    for (auto& block : blocks) {
        if (block.tool) {
            positions.push_back(&block);
            results.push_back(std::move(block));
        }
    }
    const auto index = [&](const Block& block) {
        const auto found = order.find(block.id);
        return found == order.end() ? std::size_t{0} : found->second;
    };
    std::stable_sort(results.begin(), results.end(),
                     [&](const Block& a, const Block& b) { return index(a) < index(b); });
    for (std::size_t i = 0; i < results.size(); ++i) {
        *positions[i] = std::move(results[i]);
    }
}

void sort_tool_results(std::vector<Turn>& turns) {
    ToolOrder order;
    for (auto& turn : turns) {
        if (turn.role == "assistant") {
            read_tool_order(array_option(*turn.source, "tool_calls"), order);
        } else if (turn.role == "user" && !order.empty()) {
            reorder_tool_blocks(turn.blocks, order);
        }
    }
}

std::vector<Turn> chat_turns(const OrderedObject& chat, const Array& tools) {
    const auto& messages = array_option(chat, "messages");
    if (messages.empty()) {
        throw std::invalid_argument("Expected a nonempty messages array");
    }
    std::vector<Turn> turns;
    turns.reserve(messages.size() + (tools.empty() ? 0 : 1));
    for (const auto& value : messages) {
        const auto& message = object(value, "message");
        auto turn = message_turn(message);
        if (turn.role == "user" && !turns.empty() && turns.back().role == "user" &&
            (text_option(message, "role") == "tool" || turns.back().task.empty())) {
            auto& blocks = turns.back().blocks;
            blocks.insert(blocks.end(), std::make_move_iterator(turn.blocks.begin()),
                          std::make_move_iterator(turn.blocks.end()));
        } else {
            turns.push_back(std::move(turn));
        }
    }
    if (!tools.empty()) {
        if (turns.front().role != "system") {
            turns.insert(turns.begin(), Turn{"system", {}, nullptr, &tools, {}});
        } else if (turns.front().tools->empty()) {
            turns.front().tools = &tools;
        }
    }
    sort_tool_results(turns);
    return turns;
}

void append_tool_schemas(Prompt& prompt, const Array& tools) {
    prompt += "\n\n";
    prompt += tool_preamble;
    for (const auto& value : tools) {
        const auto& tool = object(value, "tool");
        const auto& function = function_call(tool);
        auto schema = function;
        std::erase_if(schema, [](const auto& field) { return field.first == "namespace"; });
        auto name = qualified_name(tool_name(tool, function));
        auto found = std::ranges::find(schema, "name", &OrderedObject::value_type::first);
        found->second = std::move(name);
        const auto* space = supplied(tool, "namespace");
        if (space == nullptr) {
            space = supplied(function, "namespace");
        }
        if (space != nullptr && space->ordered_object() != nullptr) {
            const auto description = text_option(*space->ordered_object(), "description");
            if (!description.empty()) {
                auto combined = std::string(description) + '\n';
                combined += text_option(function, "description");
                found = std::ranges::find(schema, "description", &OrderedObject::value_type::first);
                if (found == schema.end()) {
                    schema.emplace_back("description", std::move(combined));
                } else {
                    found->second = std::move(combined);
                }
            }
        }
        if (&value != &tools.front()) {
            prompt += "\n";
        }
        prompt.literal(server::chat_template_json(std::move(schema)));
    }
    prompt += "\n\nYou MUST strictly follow the above defined tool name and parameter "
              "schemas to invoke tool calls.\n";
}

OrderedObject dsml_arguments(const Value* original) {
    if (original == nullptr) {
        return {};
    }
    if (const auto* fields = original->ordered_object()) {
        return *fields;
    }
    if (const auto text = original->string()) {
        try {
            auto decoded = parse_json(*text);
            if (const auto nested = decoded.string()) {
                decoded = parse_json(*nested);
            }
            if (auto* fields = decoded.ordered_object()) {
                return std::move(*fields);
            }
        } catch (const json::ParseError&) {
            return {{"arguments", *original}};
        }
    }
    return {{"arguments", *original}};
}

void append_tool_calls(Prompt& prompt, const Array& calls) {
    prompt += "\n\n";
    prompt += calls_open;
    for (const auto& value : calls) {
        const auto& call = object(value, "assistant tool call");
        const auto& function = function_call(call);
        prompt += "\n";
        prompt += invoke_open;
        prompt += " name=\"";
        prompt.literal(qualified_name(tool_name(call, function)));
        prompt += "\">\n";
        const auto arguments = dsml_arguments(supplied(function, "arguments"));
        for (const auto& [name, arg] : arguments) {
            if (name.contains('"')) {
                throw std::invalid_argument("DSML parameter names cannot contain a quote");
            }
            if (&arg != &arguments.front().second) {
                prompt += '\n';
            }
            prompt += param_open;
            prompt += " name=\"";
            prompt.literal(name);
            const auto text = arg.string();
            prompt += text ? R"(" string="true">)" : R"(" string="false">)";
            if (text) {
                prompt.literal(*text);
            } else {
                prompt.literal(server::chat_template_json(arg));
            }
            prompt += param_close;
        }
        prompt += '\n';
        prompt += invoke_close;
    }
    prompt += '\n';
    prompt += calls_close;
}

void append_turn(Prompt& prompt, const Turn& turn, std::size_t index, bool reasoning,
                 bool continuation) {
    if (turn.role == "system") {
        if (index != 0) {
            prompt += system_marker;
        }
        append_blocks(prompt, turn.blocks);
        if (!turn.tools->empty()) {
            append_tool_schemas(prompt, *turn.tools);
        }
        const auto* schema =
            turn.source != nullptr ? supplied(*turn.source, "response_format") : nullptr;
        if (schema != nullptr) {
            prompt += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following "
                      "schema to reply:\n";
            prompt.literal(server::chat_template_json(*schema));
        }
    } else if (turn.role == "user") {
        prompt += user_marker;
        append_blocks(prompt, turn.blocks);
    } else if (turn.role == "latest_reminder") {
        prompt += reminder_marker;
        append_blocks(prompt, turn.blocks);
    } else {
        auto thought = text_option(*turn.source, "reasoning");
        if (supplied(*turn.source, "reasoning") == nullptr) {
            thought = supplied(*turn.source, "reasoning_content") != nullptr
                          ? text_option(*turn.source, "reasoning_content")
                          : text_option(*turn.source, "thinking");
        }
        if (reasoning) {
            prompt.literal(thought, true);
            prompt += think_close;
        }
        append_blocks(prompt, turn.blocks, true);
        const auto& calls = array_option(*turn.source, "tool_calls");
        if (!calls.empty()) {
            append_tool_calls(prompt, calls);
        }
        if (!continuation && !flag(*turn.source, "wo_eos", false)) {
            prompt += eos;
        }
    }
}

void append_task(Prompt& prompt, std::string_view task, bool thinking) {
    if (task != "action" && task != "query" && task != "authority" && task != "domain" &&
        task != "title" && task != "read_url") {
        throw std::invalid_argument("Invalid DeepSeek-V4.1 task: " + std::string(task));
    }
    if (task == "action") {
        prompt += assistant;
        prompt += thinking ? think_open : think_close;
    }
    prompt += "<｜";
    prompt += task;
    prompt += "｜>";
}

bool starts_turn(const Turn& turn, std::size_t index) {
    return (turn.role == "system" && index > 0) ||
           (turn.role == "user" &&
            (turn.blocks.empty() ||
             std::ranges::any_of(turn.blocks, [](const auto& block) { return !block.tool; })));
}

bool starts_reply(const Turn& turn, std::size_t index) {
    return turn.role == "user" || (turn.role == "system" && index > 0);
}

void append_reply_start(Prompt& prompt, bool thinking, std::size_t* retention) {
    if (retention != nullptr) {
        *retention = prompt.text.size();
    }
    prompt += assistant;
    prompt += thinking ? think_open : think_close;
}

int last_user_turn(const std::vector<Turn>& turns) {
    for (auto remaining = turns.size(); remaining > 0; --remaining) {
        const auto index = remaining - 1;
        if (starts_turn(turns[index], index)) {
            return static_cast<int>(index);
        }
    }
    return -1;
}

std::string render_prompt(const OrderedObject& chat, int32_t input, const Array& tools,
                          std::size_t* retention, std::vector<SglangModelLiteralV1>* literals) {
    const bool thinking = thinking_enabled(chat);
    const int budget = reasoning_budget(chat);
    const bool generation =
        flag(chat, "add_generation_prompt", input != SGLANG_MODEL_CHAT_TEMPLATE);
    const bool continuation = flag(chat, "continue_final_message", false);
    auto turns = chat_turns(chat, tools);
    if (continuation &&
        (turns.back().role != "assistant" || flag(chat, "add_generation_prompt", false))) {
        throw std::invalid_argument("continue_final_message requires a final assistant message "
                                    "without add_generation_prompt");
    }
    const bool drop =
        flag(chat, "drop_thinking", true) && std::ranges::none_of(turns, [](const auto& turn) {
            return turn.tools != nullptr && !turn.tools->empty();
        });
    const auto last_user = last_user_turn(turns);
    Prompt prompt{std::string(bos), literals};
    if (thinking || turns.front().role == "system") {
        prompt += system_marker;
    }
    if (thinking) {
        prompt += "Reasoning Effort: " + std::to_string(budget) +
                  " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    }
    for (std::size_t i = 0; i < turns.size(); ++i) {
        const auto& turn = turns[i];
        const bool last = i + 1 == turns.size();
        const bool recent = static_cast<int>(i) >= last_user;
        const bool reason = thinking && (!drop || static_cast<int>(i) > last_user) &&
                            (i == 0 || turns[i - 1].task.empty());
        append_turn(prompt, turn, i, reason, last && continuation);
        if (!last && turns[i + 1].role != "assistant" && turns[i + 1].role != "latest_reminder") {
            continue;
        }
        if (!turn.task.empty()) {
            append_task(prompt, turn.task, thinking);
        } else if ((!last || generation) && starts_reply(turn, i)) {
            append_reply_start(prompt, thinking && (!drop || recent), last ? retention : nullptr);
        }
    }
    return std::move(prompt.text);
}

std::string rendered_chat(SglangStringV1 text, int32_t input, const SglangModelToolsV1* tools,
                          std::size_t* retention, std::vector<SglangModelLiteralV1>* literals) {
    if (input < SGLANG_MODEL_CHAT_TEMPLATE || input > SGLANG_MODEL_CHAT_OPENAI_RAW) {
        throw std::invalid_argument("Invalid model chat input");
    }
    if (retention != nullptr) {
        *retention = 0;
    }
    const auto source = parse_json(view(text));
    const auto& chat = object(source, "chat request");
    Value selected(Array{});
    if (tools == nullptr) {
        selected = Value(select_tools(chat).tools);
    } else if (tools->tools.size != 0) {
        selected = parse_json(view(tools->tools));
    }
    const auto* definitions = selected.array();
    if (definitions == nullptr) {
        throw std::invalid_argument("Expected an array of selected function tools");
    }
    return render_prompt(chat, input, *definitions, retention, literals);
}

template <class Model>
int render_with_retention([[maybe_unused]] Model model, SglangStringV1 text, int32_t input,
                          const SglangModelToolsV1* tools, SglangModelByteSinkV1 sink, void* output,
                          size_t* retention, SglangErrorV1* error) {
    try {
        const auto prompt = rendered_chat(text, input, tools, retention, nullptr);
        return delivered(error, sink(output, bytes(prompt)));
    } catch (const std::exception&) {
        return current_exception(error);
    }
}

template <class Model>
int render_with_literals([[maybe_unused]] Model model, SglangStringV1 text, int32_t input,
                         const SglangModelToolsV1* tools, SglangModelPromptSinkV1 sink,
                         void* output, size_t* retention, SglangErrorV1* error) {
    try {
        std::vector<SglangModelLiteralV1> literals;
        const auto prompt = rendered_chat(text, input, tools, retention, &literals);
        return delivered(error, sink(output, bytes(prompt), literals.data(), literals.size()));
    } catch (const std::exception&) {
        return current_exception(error);
    }
}

}

constinit const decltype(SglangModelV1::render_chat_with_retention) render_chat_with_retention =
    render_with_retention<void*>;
constinit const decltype(SglangModelV1::render_chat_with_literals) render_chat_with_literals =
    render_with_literals<void*>;

int render_chat(void* context, SglangStringV1 text, int32_t input, const SglangModelToolsV1* tools,
                SglangModelByteSinkV1 sink, void* output, SglangErrorV1* error) {
    return render_chat_with_retention(context, text, input, tools, sink, output, nullptr, error);
}

}
