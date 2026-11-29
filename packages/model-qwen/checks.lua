if has_config("chat-output-chunks") then
    target("chat-output-chunks")
        set_kind("binary")
        set_targetdir("$(builddir)/bin")
        add_deps("sglang_model_qwen_text")
        add_includedirs("src/plugin")
        add_files("tests/text/chat_output_chunks.cpp")
    target_end()
end
