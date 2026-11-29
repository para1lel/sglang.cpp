for _, name in ipairs({
    "batch-graph-lanes", "chat-output-chunks", "constraint-check", "decode-bandwidth-check",
    "decoder-batch-plan-check", "fp8-prefill-tiling-check", "generated-logprobs-check",
    "grouped-head-routes", "lmcache-state-check", "media-preprocess-check", "sampling-check",
    "text-tokenizer-check",
    "tp2-verification-row-copy-check",
}) do
    option(name)
        set_default(false)
    option_end()
end
