option("ops-sm100-attention-version")
    set_default("1.0.0")
    set_showmenu(true)
option_end()

for _, name in ipairs({"mxfp8-gqa-check", "long-decode-check", "tp2-local-attention-check"}) do
    option(name)
        set_default(false)
        set_showmenu(true)
    option_end()
end
