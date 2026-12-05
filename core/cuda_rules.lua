rule("sglang.cuda.device-lto")
    on_load(function (target)
        local shared_sources = target:values("sglang.cuda.lto_shared_sources")
        if shared_sources == nil then
            return
        end
        local arch = target:values("sglang.cuda.lto_arch")
        local flags = table.join({"-rdc=true", "-gencode=arch=compute_" .. arch .. ",code=lto_" ..
                                  arch}, table.wrap(target:values("sglang.cuda.lto_shared_flags")))
        local directory = path.absolute(path.join(target:autogendir(), "cuda-link"),
                                        os.projectdir())
        os.mkdir(directory)
        for _, source in ipairs(table.wrap(shared_sources)) do
            local alias = path.join(directory, target:name() .. "_" .. path.filename(source))
            if os.islink(alias) and os.readlink(alias) ~= source then
                os.rm(alias)
            end
            if not os.islink(alias) then
                os.ln(source, alias)
            end
            target:add("files", alias, {force = {cuflags = flags}})
        end
    end)
    before_link(function (target, opt)
        import("core.base.option")
        import("core.project.depend")
        import("core.tool.linker")
        import("utils.progress")

        local objects = {}
        for _, batch in pairs(target:sourcebatches()) do
            if batch.sourcekind == "cu" then
                table.join2(objects, batch.objectfiles)
            end
        end
        local stem = target:basename() .. "_gpucode.cu"
        local output = target:objectfile(path.join("rules", "cuda", "devlink", stem))
        table.insert(target:objectfiles(), output)

        local arch = target:values("sglang.cuda.lto_arch")
        local link = linker.load("gpucode", "cu", {target = target})
        local flags = {"-m64", "-dlink", "-dlto", "-Xcompiler=-fPIC",
                       "-ccbin=" .. target:tool("cu-ccbin"),
                       "-gencode=arch=compute_" .. arch .. ",code=sm_" .. arch}
        local dryrun = option.get("dry-run")
        depend.on_changed(function ()
            progress.show(opt.progress, "${color.build.target}devlinking.$(mode) %s",
                          path.filename(output))
            if option.get("verbose") then
                print(link:linkcmd(objects, output, {linkflags = flags, rawargs = true}))
            end
            if not dryrun then
                assert(link:link(objects, output, {linkflags = flags}))
            end
        end, {dependfile = target:dependfile(output), lastmtime = os.mtime(output),
              changed = target:is_rebuilt(), values = {link:program(), flags},
              files = objects, dryrun = dryrun})
    end)
rule_end()

