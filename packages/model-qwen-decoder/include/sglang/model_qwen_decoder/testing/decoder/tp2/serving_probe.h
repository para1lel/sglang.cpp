#pragma once

#include <cstddef>
#include <filesystem>

namespace sglang {
class Decoder;
}

void watch_draft_upload(const std::filesystem::path& directory);
void inspect_serving(const sglang::Decoder& decoder, int world);
void check_tp2_prefill_plan();
void check_serving_reductions(const char* label, std::size_t minimum_rows);
extern "C" void watch_serving_draft(bool decode);
