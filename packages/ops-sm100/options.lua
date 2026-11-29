option("ops-sm100-version")
    set_default("1.0.0")
    set_showmenu(true)
option_end()

option("ops-sm100-embedding")
    set_default("scalar")
    set_values("scalar", "paired")
    set_showmenu(true)
option_end()

for _, name in ipairs({"gdn-check", "tensor-core-check", "decode-fp8-alias-check",
                       "decode-bandwidth-check", "ops-sm100-embedding-check"}) do
    option(name)
        set_default(false)
        set_showmenu(true)
    option_end()
end
