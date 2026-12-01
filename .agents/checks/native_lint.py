import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from function_spans import HEADER_SUFFIXES, project_include_dirs
from native_tokens import DIRECTIVE_IDENTIFIER, SPLICE
from tool_process import invoke as invoke_tool

SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".cu"}
CUDA_SUFFIXES = {".cu", ".cuh"}
SM100A_SOURCES = {
    "src/prefill_fp8_sm100.cu",
    "src/runtime/backend/mnnvl_ar.cu",
    "src/text/decode_proj_bf16.cu",
    "src/text/decode_proj_fp8.cu",
    "src/text/decode_proj_host.cu",
    "src/text/decode_proj_sm100.cu",
    "src/text/draft_depth.cu",
    "src/text/draft_seed_fc_sm100.cu",
    "src/text/gqa/decode_layout.cu",
    "src/text/gqa/device_geometry.cu",
    "src/text/gqa/prefill_common.cu",
    "src/text/gqa/tmem_ops.cu",
    "src/text/gqa/tmem_staged.cu",
    "src/text/gqa/tmem_staged_kernels.cu",
    "src/text/gqa_decode_long.cu",
    "src/text/gqa_decode_split.cu",
    "src/text/mxfp8_gqa_prefill_tmem.cu",
    "src/text/prefill_down_sm100.cu",
    "src/text/prefill_gdn_gates_sm100.cu",
    "src/text/tc_vocab.cu",
}
GQA_DEVICE_SOURCES = {
    "src/text/gqa/decode_layout.cu",
    "src/text/gqa/device_geometry.cu",
    "src/text/gqa/prefill_common.cu",
}
MEDIA_SOURCES = {"media_mp4.cpp", "media_png.cpp"}
PROBES = ("tools/toolchain-probe.cpp", "tools/toolchain-probe.cu")
BLOCK_COMMENT = rb"/\*[^*]*\*+(?:[^/*][^*]*\*+)*/"
INCLUDE_SPACE = rb"(?:[ \t\v\f]|" + BLOCK_COMMENT + rb")*"
INCLUDE_TOKEN = re.compile(
    rb"^"
    + INCLUDE_SPACE
    + rb"(?:#|%:)"
    + INCLUDE_SPACE
    + rb"include(?!"
    + DIRECTIVE_IDENTIFIER
    + rb")"
    + INCLUDE_SPACE
    + rb"""(?:"(?P<quoted>[^"\r\n]+)"|<(?P<angled>[^>\r\n]+)>|(?P<macro>[^/"<\s]))"""
    + rb'|R"(?P<delimiter>[^ ()\\\t\v\f\r\n]{0,16})\(.*?\)(?P=delimiter)"'
    + rb"|"
    + BLOCK_COMMENT
    + rb"|//[^\r\n]*"
    + rb"""|"(?:\\[^\r\n]|[^"\\\r\n])*"|'(?:\\[^\r\n]|[^'\\\r\n])*'""",
    re.MULTILINE | re.DOTALL,
)
TRACE = re.compile(r"(?m)^\.+ (.+)$\n?")
DIAGNOSTIC = re.compile(
    r"(?m)^(.+?):(\d+):(\d+): (?:warning|(?:fatal )?error): (.*?)"
    r"(?: \[([^\]\n]+)\])?$",
)
TOOL_ERROR = re.compile(r"(?m)^(?:fatal )?error: ")
CUTLASS_PACKAGE = re.compile(
    r'package\("sglang-cutlass-headers"\).*?add_versions\("([\w.]+)", "([\da-f]{64})"\)',
    re.DOTALL,
)
CUTLASS_MISSING = re.compile(r"'(?:cutlass|cute)/[^']+' file not found")
NVCC_HINT_WARNING = (
    "clang-diagnostic-unknown-attributes",
    "unknown attribute 'nv_inline_hint' ignored",
)
MUTABLE_GLOBAL = "cppcoreguidelines-avoid-non-const-global-variables"
GLOBAL_NAME = re.compile(r"variable '([A-Za-z_]\w*)' is non-const and globally accessible,")

FLASHMLA_SOURCE = "packages/ops-deepseek-v41/flashmla/flashmla_attention.cu"
FLASHMLA_RECIPE = "packages/ops-deepseek-v41/flashmla/build.sh"
DEEPGEMM_SOURCES = {
    "packages/model-deepseek-v41/src/ffn/mega_gate.cu",
    "packages/model-deepseek-v41/src/ffn/megamoe.cu",
    "packages/model-deepseek-v41/src/mhc_prenorm.cu",
    "packages/model-deepseek-v41/src/wide_mhc.cu",
}
DEEPGEMM_RECIPE = "packages/model-deepseek-v41/xmake.lua"
PAGED_INDEX_DIR = "packages/ops-deepseek-v41/paged_index"
PAGED_INDEX_RECIPE = f"{PAGED_INDEX_DIR}/build.sh"
PAGED_INDEX_GEMM = f"{PAGED_INDEX_DIR}/vendor_launch.cu"
PAGED_INDEX_SELECT = f"{PAGED_INDEX_DIR}/deepselect_launch.cu"
PAGED_INDEX_SOURCES = {PAGED_INDEX_GEMM, PAGED_INDEX_SELECT, f"{PAGED_INDEX_DIR}/index_adapter.cu"}


@dataclass(frozen=True)
class PinnedHeaders:
    repository: str
    revision: str
    checksum: str
    archive_variable: str
    directories: tuple[str, ...]

    def includes(self, root: Path, prefix: Path, temporary: Path) -> list[Path]:
        target = temporary / self.checksum
        if not target.is_dir():
            self.extract(root, self.archive(prefix), target)
        return [target / directory for directory in self.directories]

    def archive(self, prefix: Path) -> Path | None:
        if configured := os.environ.get(self.archive_variable):
            return Path(configured).resolve()
        name = self.repository.rsplit("/", 1)[-1].lower()
        archive = host_cache(prefix) / name / self.checksum / f"{name}-{self.revision}.tar.gz"
        return archive if archive.is_file() else None

    def extract(self, root: Path, archive: Path | None, target: Path) -> None:
        if archive is None:
            archive = target.with_suffix(".tar.gz")
            url = f"https://codeload.github.com/{self.repository}/tar.gz/{self.revision}"
            result = invoke_tool(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--max-time",
                    "180",
                    "--retry",
                    "1",
                    "--output",
                    str(archive),
                    url,
                ],
                root,
                timeout=380,
            )
            if result.returncode:
                output = result.stderr.decode(errors="replace").rstrip()
                raise RuntimeError(f"Could not fetch {self.repository} headers:\n{output}")
        with archive.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != self.checksum:
                raise ValueError(f"{archive} SHA-256 mismatch (expected {self.checksum}).")
            handle.seek(0)
            with tarfile.open(fileobj=handle, mode="r|gz") as source:
                for member in source:
                    _, _, relative = member.name.partition("/")
                    if member.isfile() and relative.startswith(self.directories):
                        member.name = relative
                        source.extract(member, target, filter="data")
        if missing := [
            directory for directory in self.directories if not (target / directory).is_dir()
        ]:
            raise ValueError(f"Missing {self.repository} directories: {', '.join(missing)}")


def shell_pin(recipe: str, variable: str, length: int) -> str:
    match = re.search(rf"^{variable}=([0-9a-f]{{{length}}})$", recipe, re.MULTILINE)
    if not match:
        raise ValueError(f"Could not read {variable} from the native dependency recipe.")
    return match[1]


def flashmla_includes(root: Path, prefix: Path, temporary: Path) -> list[str]:
    recipe = (root / FLASHMLA_RECIPE).read_text(encoding="utf-8")
    flashmla = PinnedHeaders(
        "vllm-project/FlashMLA",
        shell_pin(recipe, "flash_rev", 40),
        shell_pin(recipe, "flash_sha", 64),
        "SGLANG_FLASHMLA_ARCHIVE",
        ("csrc/",),
    )
    cutlass = PinnedHeaders(
        "NVIDIA/cutlass",
        shell_pin(recipe, "cutlass_rev", 40),
        shell_pin(recipe, "cutlass_sha", 64),
        "SGLANG_FLASHMLA_CUTLASS_ARCHIVE",
        ("include/",),
    )
    (csrc,) = flashmla.includes(root, prefix, temporary)
    return system_includes(
        [
            csrc,
            csrc / "cuda_kernels",
            csrc / "3rdparty/kerutils/include",
            *cutlass.includes(root, prefix, temporary),
        ]
    )


def xmake_headers(
    recipe: str, package: str, repository: str, variable: str, directories: tuple[str, ...]
) -> PinnedHeaders:
    stanza = recipe.partition(f'package("{package}")')[2].partition("package_end()")[0]
    pin = re.search(r'tar\.gz/"\s*\.\.\s*"([0-9a-f]{40})"', stanza)
    digest = re.search(r'add_versions\("[^"\n]+", "([0-9a-f]{64})"\)', stanza)
    if pin is None or digest is None:
        raise ValueError(f"Could not read {package} from the native dependency recipe.")
    return PinnedHeaders(repository, pin[1], digest[1], variable, directories)


def deepgemm_includes(root: Path, prefix: Path, temporary: Path) -> list[str]:
    recipe = (root / DEEPGEMM_RECIPE).read_text(encoding="utf-8")
    deepgemm = xmake_headers(
        recipe,
        "sglang-deepgemm-headers",
        "deepseek-ai/DeepGEMM",
        "SGLANG_DEEPGEMM_ARCHIVE",
        ("deep_gemm/include/",),
    )
    cutlass = xmake_headers(
        recipe,
        "sglang-deepgemm-cutlass-headers",
        "NVIDIA/cutlass",
        "SGLANG_DEEPGEMM_CUTLASS_ARCHIVE",
        ("include/",),
    )
    return system_includes(
        deepgemm.includes(root, prefix, temporary) + cutlass.includes(root, prefix, temporary)
    )


def patched_headers(
    root: Path, prefix: Path, temporary: Path, dependency: PinnedHeaders, patch: Path
) -> list[Path]:
    variant = temporary / hashlib.sha256(patch.read_bytes()).hexdigest()
    target = variant / dependency.checksum
    if target.is_dir():
        return dependency.includes(root, prefix, variant)
    variant.mkdir(exist_ok=True)
    directories = dependency.includes(root, prefix, variant)
    result = invoke_tool(
        ["patch", "--batch", "-p1", "-d", str(target), "-i", str(patch)],
        root,
        timeout=30,
    )
    if result.returncode:
        output = (result.stdout + result.stderr).decode(errors="replace").rstrip()
        raise RuntimeError(f"Could not patch {dependency.repository} headers:\n{output}")
    return directories


def paged_index_includes(root: Path, prefix: Path, temporary: Path, name: str) -> list[str]:
    recipe = (root / PAGED_INDEX_RECIPE).read_text(encoding="utf-8")
    cutlass = PinnedHeaders(
        "NVIDIA/cutlass",
        shell_pin(recipe, "cutlass_rev", 40),
        shell_pin(recipe, "cutlass_sha", 64),
        "SGLANG_DEEPGEMM_CUTLASS_ARCHIVE",
        ("include/",),
    )
    if name == PAGED_INDEX_GEMM:
        dependency = PinnedHeaders(
            "deepseek-ai/DeepGEMM",
            shell_pin(recipe, "gemm_rev", 40),
            shell_pin(recipe, "gemm_sha", 64),
            "SGLANG_DEEPGEMM_ARCHIVE",
            ("deep_gemm/include/",),
        )
        patch = root / PAGED_INDEX_DIR / "shared-page-table.patch"
        directories = patched_headers(root, prefix, temporary, dependency, patch)
    else:
        dependency = PinnedHeaders(
            "vllm-project/DeepSelect",
            shell_pin(recipe, "select_rev", 40),
            shell_pin(recipe, "select_sha", 64),
            "SGLANG_DEEPSELECT_ARCHIVE",
            ("csrc/",),
        )
        patch = root / PAGED_INDEX_DIR / "deepselect-const-asm.patch"
        (csrc,) = patched_headers(root, prefix, temporary, dependency, patch)
        directories = [csrc, csrc / "3rdparty/kerutils/include"]
    return system_includes(directories + cutlass.includes(root, prefix, temporary))


LineSelection = dict[str, list[tuple[int, int]] | None]
IncludeParents = defaultdict[str, set[str]]
FindingKey = tuple[str, int | None, int, str, str]


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    column: int
    message: str
    check: str
    output: str

    @property
    def critical(self) -> bool:
        return self.check.startswith("clang-analyzer-")

    @property
    def compiler_error(self) -> bool:
        return not self.check or self.check == "clang-diagnostic-error"

    def key(self, line: int | None) -> FindingKey:
        return self.path, line, self.column, self.check, self.message


def tool_output(arguments: list[str], root: Path) -> tuple[int, str]:
    result = invoke_tool(arguments, root, merge_stderr=True, timeout=120)
    return result.returncode, result.stdout.decode(errors="replace")


def include_directives(source: bytes) -> Iterator[tuple[bytes, bytes]]:
    source = re.sub(SPLICE, b"", source.removeprefix(b"\xef\xbb\xbf"))
    for match in INCLUDE_TOKEN.finditer(source):
        if match["quoted"] is not None:
            yield b'"', match["quoted"]
        elif match["angled"] is not None:
            yield b"<", match["angled"]
        elif match["macro"] is not None:
            yield b"", b""


def include_parents(root: Path) -> tuple[IncludeParents, set[str]]:
    parents: IncludeParents = defaultdict(set)
    macro_owners = set()
    for owner in root.rglob("*"):
        if owner.suffix.lower() not in SOURCE_SUFFIXES | HEADER_SUFFIXES or not owner.is_file():
            continue
        relative, roots = owner.relative_to(root).as_posix(), project_include_dirs(root, owner)
        for quote, name in include_directives(owner.read_bytes()):
            if not quote:
                macro_owners.add(relative)
                continue
            directories = (owner.parent, *roots) if quote == b'"' else roots
            for directory in directories:
                candidate = (directory / os.fsdecode(name)).resolve()
                if candidate.is_relative_to(root) and candidate.is_file():
                    parents[candidate.relative_to(root).as_posix()].add(relative)
                    break
    return parents, macro_owners


def consumers(root: Path, headers: set[str]) -> set[str]:
    parents, macro_owners = include_parents(root)
    seen = headers | macro_owners
    pending = list(seen)
    units = set()
    while pending:
        name = pending.pop()
        if Path(name).suffix.lower() in SOURCE_SUFFIXES:
            units.add(name)
        for parent in parents[name] - seen:
            seen.add(parent)
            pending.append(parent)
    return units


def toolchain_flags(prefix: Path) -> list[str]:
    target = "x86_64-conda-linux-gnu"
    sysroot = prefix / target / "sysroot"
    if sysroot.is_dir() and (prefix / "lib/gcc" / target).is_dir():
        return [f"--target={target}", f"--gcc-toolchain={prefix}", f"--sysroot={sysroot}"]
    return []


def package_includes(prefix: Path) -> list[str]:
    sdk = prefix / "targets/x86_64-linux/include"
    nccl = sorted(prefix.glob("lib/python*/site-packages/nvidia/nccl/include"))
    includes = [sdk, sdk / "cccl", *nccl, prefix / "include"]
    if media := os.environ.get("SGLANG_LINT_MEDIA_INCLUDE"):
        includes.append(Path(media).resolve())
    return system_includes(includes)


def system_includes(includes: list[Path]) -> list[str]:
    return [
        option
        for directory in includes
        if directory.is_dir()
        for option in ("-isystem", str(directory))
    ]


def host_cache(prefix: Path) -> Path:
    manifest = os.environ.get("PIXI_PROJECT_MANIFEST")
    pixi = prefix.parent.parent
    default_root = pixi.parent if pixi.name == ".pixi" else prefix
    host_root = Path(manifest).parent if manifest else default_root
    return Path(os.environ.get("SGLANG_HOST_ROOT", host_root)) / "cache"


def cutlass_archive(root: Path, prefix: Path) -> tuple[Path, str]:
    spec = cutlass_spec(root)
    if spec is None:
        raise ValueError("Cannot read the pinned CUTLASS version and SHA-256 from xmake.lua.")
    version, checksum = spec.groups()
    if archive := os.environ.get("SGLANG_CUTLASS_ARCHIVE"):
        return Path(archive).resolve(), checksum
    return host_cache(prefix) / "cutlass" / checksum / f"cutlass-{version}.tar.gz", checksum


def extract_cutlass(archive: Path, checksum: str, destination: Path) -> list[Path]:
    if not archive.is_file():
        raise FileNotFoundError(
            f"Missing offline CUTLASS archive {archive}. Set SGLANG_CUTLASS_ARCHIVE to the "
            "verified build archive or SGLANG_LINT_CUTLASS_INCLUDE to its installed headers."
        )
    with archive.open("rb") as handle:
        digest = hashlib.sha256()
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
        if digest.hexdigest() != checksum:
            raise ValueError(
                f"CUTLASS archive SHA-256 mismatch for {archive} (expected {checksum})."
            )
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode="r|gz") as source:
            for member in source:
                _, _, relative = member.name.partition("/")
                if member.isfile() and relative.startswith(("include/", "tools/util/include/")):
                    source.extract(member, destination, filter="data")
    return [*destination.glob("*/include"), *destination.glob("*/tools/util/include")]


def cutlass_includes(root: Path, prefix: Path, temporary: Path) -> list[str]:
    if include := os.environ.get("SGLANG_LINT_CUTLASS_INCLUDE"):
        directory = Path(include).resolve()
        if not (directory / "cutlass/cutlass.h").is_file():
            raise FileNotFoundError(
                f"SGLANG_LINT_CUTLASS_INCLUDE lacks cutlass/cutlass.h: {directory}"
            )
        return system_includes([directory])
    archive, checksum = cutlass_archive(root, prefix)
    return system_includes(extract_cutlass(archive, checksum, temporary))


def cuda_flags(name: str, prefix: Path, *, sm100a: bool = False) -> tuple[list[str], ...]:
    advanced = sm100a or name in SM100A_SOURCES or name.lower().endswith(".cuh")
    arch = "sm_100a" if advanced else "sm_100"
    flags = [
        "-std=c++23",
        "-x",
        "cuda",
        f"--cuda-path={prefix}",
        "-Wno-unknown-cuda-version",
    ]
    if name == "tests/decoder/gdn_check.cu":
        flags.extend(("-DSGLANG_TEST_GDN_TILED", "-DSGLANG_TEST_GDN_CHUNK"))
    main = [*flags, "--cuda-compile-host-device", f"--cuda-gpu-arch={arch}"]
    if name in GQA_DEVICE_SOURCES:
        return main, [
            *flags,
            "--cuda-device-only",
            "--cuda-gpu-arch=sm_100",
            "-DSGLANG_GQA_DEVICE_ONLY",
        ]
    if name in {"src/text/rms_quantize.cu", "src/text/text_cuda_primitives.cu"}:
        return main, [
            *flags,
            "--cuda-device-only",
            "--cuda-gpu-arch=sm_100a",
            "-DSGLANG_TEXT_DEVICE_ONLY",
        ]
    return (main,)


def source_flags(name: str, prefix: Path) -> tuple[list[str], ...]:
    suffix = Path(name).suffix.lower()
    if suffix in CUDA_SUFFIXES:
        return cuda_flags(
            package_source(name),
            prefix,
            sm100a=name in DEEPGEMM_SOURCES
            or name in PAGED_INDEX_SOURCES
            or name == FLASHMLA_SOURCE,
        )
    if suffix == ".c":
        return (["-std=c11", "-x", "c"],)
    flags = ["-std=c++23", "-x", "c++"]
    name = package_source(name)
    if name.startswith("src/"):
        flags.append("-DSGLANG_MNNVL_AR=1")
    filename = Path(name).name
    if filename == "chat_media.cpp":
        return flags, [*flags, "-DSGLANG_MEDIA_CODECS"]
    if filename in MEDIA_SOURCES:
        flags.append("-DSGLANG_MEDIA_CODECS")
    if name in {"src/media_preprocess.cpp", "src/media_resize.cpp"}:
        flags.append("-ffp-contract=off")
    return (flags,)


def cutlass_spec(root: Path) -> re.Match[str] | None:
    for name in ("packages/ops-sm100/xmake.lua", "packages/qwen/xmake.lua", "xmake.lua"):
        path = root / name
        if path.is_file() and (spec := CUTLASS_PACKAGE.search(path.read_text(encoding="utf-8"))):
            return spec
    return None


def package_source(name: str) -> str:
    if name == "packages/parallel-runtime/src/mnnvl_ar.cu":
        return "src/runtime/backend/mnnvl_ar.cu"
    if name.startswith("packages/"):
        return name.split("/", 2)[-1]
    return name


def project_path(root: Path, path: str) -> str:
    absolute = Path(path)
    if not absolute.is_absolute():
        absolute = root / absolute
    return absolute.relative_to(root).as_posix() if absolute.is_relative_to(root) else path


def findings(root: Path, output: str) -> list[Finding]:
    output = TRACE.sub("", output)
    matches = list(DIAGNOSTIC.finditer(output))
    results = []
    for index, match in enumerate(matches):
        path, line, column, message, checks = match.groups()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(output)
        check = (checks or "").split(",", 1)[0]
        rendered = output[match.start() : end].replace(f"{root}/", "").rstrip()
        results.append(
            Finding(project_path(root, path), int(line), int(column), message, check, rendered)
        )
    return results


def cuda_shared_locations(root: Path, output: str, name: str) -> set[tuple[str, int, int]]:
    declarations = {}
    decoder = json.JSONDecoder()
    while output := output.lstrip():
        node, end = decoder.raw_decode(output)
        output = output[end:]
        if node.get("kind") != "VarDecl" or node.get("name") != name:
            continue
        location = node.get("loc", {})
        if not {"file", "line", "col"} <= location.keys():
            continue
        key = project_path(root, location["file"]), location["line"], location["col"]
        dynamic = (
            node.get("storageClass") == "extern"
            and node.get("type", {}).get("qualType", "").endswith("[]")
            and any(attr.get("kind") == "CUDASharedAttr" for attr in node.get("inner", ()))
        )
        declarations[key] = declarations.get(key, True) and dynamic
    return {key for key, dynamic in declarations.items() if dynamic}


def filter_cuda_shared(root: Path, flags: list[str], diagnostics: list[Finding]) -> list[Finding]:
    known = {}
    kept = []
    for item in diagnostics:
        match = GLOBAL_NAME.match(item.message) if item.check == MUTABLE_GLOBAL else None
        if match is None or Path(item.path).is_absolute():
            kept.append(item)
            continue
        name = match[1]
        if name not in known:
            command = [
                "clang++",
                *flags,
                "-fsyntax-only",
                "-Xclang",
                "-ast-dump=json",
                "-Xclang",
                "-ast-dump-filter",
                "-Xclang",
                name,
            ]
            result = invoke_tool(command, root, timeout=120)
            known[name] = set()
            if result.returncode == 0:
                known[name] = cuda_shared_locations(root, result.stdout.decode(), name)
        if (item.path, item.line, item.column) not in known[name]:
            kept.append(item)
    return kept


class ClangTidy:
    def __init__(
        self,
        root: Path,
        temporary: Path,
        files: LineSelection,
        baseline: Path | None,
    ) -> None:
        executable = shutil.which("clang-tidy")
        if executable is None:
            raise FileNotFoundError("Install clang-tidy from .agents/checks/requirements.txt.")
        self.root = root
        self.baseline = baseline
        self.files = files
        self.config = [executable, "--quiet", f"--config-file={root / '.clang-tidy'}"]
        self.prefix = Path(os.environ.get("CONDA_PREFIX", Path(executable).resolve().parents[1]))
        self.flags = toolchain_flags(self.prefix) + package_includes(self.prefix)
        self.wrapper = temporary / "header.cpp"
        self.cutlass: list[str] | None = None
        self.reported: set[FindingKey] = set()
        self.failed = False

    def verify(self) -> bool:
        status, output = tool_output([*self.config, "--verify-config"], self.root)
        if status:
            print(output.rstrip())
        return status == 0

    def vendor_options(self, root: Path, name: str) -> list[str]:
        prefix, temporary = self.prefix, self.wrapper.parent
        if name == FLASHMLA_SOURCE:
            return [*flashmla_includes(root, prefix, temporary), "-DFLASH_MLA_IS_BUILD_ON_CUDA"]
        if name == PAGED_INDEX_SELECT:
            return [
                *paged_index_includes(root, prefix, temporary, name),
                "-DFLASH_MLA_IS_BUILD_ON_CUDA",
            ]
        if name == PAGED_INDEX_GEMM:
            includes = paged_index_includes(root, prefix, temporary, name)
        elif name in DEEPGEMM_SOURCES:
            includes = deepgemm_includes(root, prefix, temporary)
        else:
            return []
        return [
            *includes,
            "-D__CUDACC_VER_MAJOR__=13",
            "-D__CUDACC_VER_MINOR__=4",
            "-D__CUDA_INCLUDE_COMPILER_INTERNAL_HEADERS__",
            "-include",
            "crt/sm_100_rt.h",
        ]

    def analyze(
        self, root: Path, name: str, *, trace: bool = False
    ) -> tuple[list[Finding], set[str]]:
        path = root / name
        tidy = [*self.config]
        if path.suffix.lower() in CUDA_SUFFIXES:
            tidy.append("--checks=-misc-const-correctness")
        needs_cutlass = any(
            include.startswith((b"cutlass/", b"cute/"))
            for _, include in include_directives(path.read_bytes())
        )
        if path.suffix.lower() in HEADER_SUFFIXES:
            self.wrapper.write_text(
                f"#include {json.dumps(str(path), ensure_ascii=False)}\n", encoding="utf-8"
            )
            path = self.wrapper
        diagnostics = []
        included = set()
        includes = [f"-I{directory}" for directory in project_include_dirs(root, root / name)]
        options = ["-Wall", "-Wextra", *includes, *self.flags, *self.vendor_options(root, name)]
        if trace:
            options.append("-H")
        for variant in source_flags(name, self.prefix):
            arguments = [*tidy, str(path), "--", *variant, *options]
            status, output = self.invoke(root, arguments, needs_cutlass=needs_cutlass)
            observed = findings(root, output)
            if status not in {0, 1} or TOOL_ERROR.search(output) or (status and not observed):
                message = f"clang-tidy failed for {name} (exit {status})"
                raise RuntimeError(f"{message}\n{output.rstrip()}")
            if "cuda" in variant:
                compile_flags = [str(path), *variant, *options, *(self.cutlass or [])]
                observed = filter_cuda_shared(root, compile_flags, observed)
            diagnostics.extend(observed)
            if trace:
                included.update(project_path(root, entry) for entry in TRACE.findall(output))
        return diagnostics, included

    def invoke(self, root: Path, arguments: list[str], *, needs_cutlass: bool) -> tuple[int, str]:
        if self.cutlass is None and not needs_cutlass:
            status, output = tool_output(arguments, root)
            if not CUTLASS_MISSING.search(output):
                return status, output
        if self.cutlass is None:
            self.cutlass = cutlass_includes(self.root, self.prefix, self.wrapper.parent)
        return tool_output([*arguments, *self.cutlass], root)

    def report(self, item: Finding) -> None:
        key = item.key(item.line)
        if key not in self.reported:
            print(item.output)
            self.reported.add(key)
        self.failed = True

    def inspect(self, name: str, *, trace: bool = False) -> set[str]:
        diagnostics, covered = self.analyze(self.root, name, trace=trace)
        delta = []
        for item in diagnostics:
            if (item.check, item.message) == NVCC_HINT_WARNING:
                continue
            if item.compiler_error or selected(item, self.files):
                self.report(item)
            elif item.critical:
                delta.append(item)
        if delta:
            self.inspect_delta(name, delta)
        return covered

    def inspect_delta(self, name: str, current: list[Finding]) -> None:
        old_findings = set()
        baseline = self.baseline
        if baseline is not None and (baseline / name).is_file():
            previous, _ = self.analyze(baseline, name)
            if not any(item.compiler_error for item in previous):
                old_findings = {item.key(item.line) for item in previous if item.critical}
        if not old_findings or baseline is None:
            for item in current:
                self.report(item)
            return
        locations = {}
        for item in current:
            if item.path not in locations:
                locations[item.path] = unchanged_lines(baseline, self.root, item.path)
            mapping = locations[item.path]
            line = item.line if mapping is None else mapping.get(item.line)
            if item.key(line) not in old_findings:
                self.report(item)


def unchanged_lines(original: Path, current: Path, name: str) -> dict[int, int] | None:
    if Path(name).is_absolute():
        return None
    old_path = original / name
    new_path = current / name
    if not old_path.is_file() or not new_path.is_file():
        return {}
    old_lines = old_path.read_bytes().splitlines()
    new_lines = new_path.read_bytes().splitlines()
    if old_lines == new_lines:
        return None
    matching = SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_matching_blocks()
    return {
        new + offset + 1: old + offset + 1 for old, new, size in matching for offset in range(size)
    }


def selected(item: Finding, files: LineSelection) -> bool:
    if item.path not in files:
        return False
    ranges = files[item.path]
    return ranges is None or any(start <= item.line <= end for start, end in ranges)


def inspect_selected(engine: ClangTidy) -> None:
    root, baseline, files = engine.root, engine.baseline, engine.files
    headers = {name for name in files if Path(name).suffix.lower() in HEADER_SUFFIXES}
    units = {name for name in files if name not in headers and (root / name).is_file()}
    if not files:
        units.update(name for name in PROBES if (root / name).is_file())
    uncovered = {name for name in headers if (root / name).is_file()}
    if uncovered:
        units.update(consumers(root, uncovered))
    if baseline is not None:
        previous = {name for name in headers if (baseline / name).is_file()}
        if previous:
            units.update(name for name in consumers(baseline, previous) if (root / name).is_file())
    for name in sorted(units):
        uncovered -= engine.inspect(name, trace=bool(uncovered))
    for header in sorted(uncovered):
        if header in uncovered:
            uncovered -= engine.inspect(header, trace=True)
            if header in uncovered:
                raise RuntimeError(f"clang-tidy could not confirm analysis of {header}.")


def run(root: Path, files: LineSelection, *, baseline: Path | None = None) -> bool:
    try:
        with tempfile.TemporaryDirectory(prefix="sglang-clang-tidy-") as directory:
            engine = ClangTidy(root, Path(directory), files, baseline)
            if not engine.verify():
                return False
            inspect_selected(engine)
            return not engine.failed
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
        tarfile.TarError,
    ) as error:
        print(f"Native lint error: {error}")
        return False
