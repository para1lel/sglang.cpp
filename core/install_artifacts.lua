import("core.base.option")

local function install_file(source, destination, mode)
    local temporary = path.join(path.directory(destination), path.filename(os.tmpfile()))
    try {
        function ()
            os.vrunv("install", {"-D", "-m", mode, source, temporary})
            os.vrunv("mv", {"-fT", "--", temporary, destination})
        end,
        catch {
            function (errors)
                os.tryrm(temporary)
                raise(errors)
            end
        }
    }
end

local function install_data(sources, destinations, installed)
    for index, source in ipairs(sources or {}) do
        local destination = destinations[index]
        if not installed[destination] then
            install_file(source, destination, "0644")
            installed[destination] = true
        end
    end
end

function package(target)
    local installed = {}
    local includedir = target:includedir()
    local installdir = target:installdir()
    local libraries = option.get("libraries") ~= false
    local headers = option.get("headers") ~= false
    if libraries then
        local mode = target:is_shared() and "0755" or "0644"
        install_file(target:targetfile(), path.join(target:libdir(), target:filename()), mode)
    end
    if headers then
        local sources, destinations = target:headerfiles(includedir, {installonly = true})
        install_data(sources, destinations, installed)
    end
    local sources, destinations = target:installfiles(installdir)
    install_data(sources, destinations, installed)
    for _, dependency in ipairs(target:orderdeps()) do
        if libraries and dependency:is_shared() and os.isfile(dependency:targetfile()) then
            local destination = path.join(target:libdir(), dependency:filename())
            install_file(dependency:targetfile(), destination, "0755")
        end
        if headers then
            local sources, destinations = dependency:headerfiles(includedir,
                {installonly = true, interface = true})
            install_data(sources, destinations, installed)
        end
        local sources, destinations = dependency:installfiles(installdir, {interface = true})
        install_data(sources, destinations, installed)
    end
end

function composition(target)
    local bindir = target:bindir()
    local installed = {}
    install_file(target:targetfile(), path.join(bindir, target:filename()), "0755")
    for _, dependency in ipairs(target:orderdeps()) do
        if dependency:is_shared() then
            local relative = path.relative(dependency:targetfile(), target:targetdir())
            install_file(dependency:targetfile(), path.join(bindir, relative), "0755")
        end
        if dependency:values("sglang.plugin.name") then
            local sources, destinations = dependency:installfiles(target:installdir())
            install_data(sources, destinations, installed)
        end
        local headers, destinations = dependency:headerfiles(target:includedir(),
                                                              {installonly = true})
        install_data(headers, destinations, installed)
    end
    local filename = target:values("sglang.composition.manifest")
                     or path.filename(target:targetfile()) .. ".runtime.json"
    install_file(path.join(target:targetdir(), filename), path.join(bindir, filename), "0644")
end
