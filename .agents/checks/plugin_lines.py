from __future__ import annotations

import json
import re
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from markdown_it import MarkdownIt

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


LIMIT = 30_000
SOURCE_SUFFIXES = {
    ".asm",
    ".awk",
    ".bash",
    ".bat",
    ".bzl",
    ".c",
    ".c++",
    ".cc",
    ".cl",
    ".cmake",
    ".cmd",
    ".cpp",
    ".cs",
    ".css",
    ".cu",
    ".cuh",
    ".cxx",
    ".dart",
    ".f",
    ".f90",
    ".fish",
    ".glsl",
    ".go",
    ".gradle",
    ".groovy",
    ".h",
    ".h++",
    ".hh",
    ".hpp",
    ".hxx",
    ".inl",
    ".ipp",
    ".java",
    ".jl",
    ".js",
    ".jsx",
    ".kt",
    ".kts",
    ".ll",
    ".lua",
    ".m",
    ".mak",
    ".metal",
    ".mjs",
    ".mk",
    ".mm",
    ".ninja",
    ".nix",
    ".php",
    ".pl",
    ".pm",
    ".proto",
    ".ps1",
    ".ptx",
    ".py",
    ".pyi",
    ".r",
    ".rb",
    ".rs",
    ".s",
    ".scala",
    ".sh",
    ".sql",
    ".swift",
    ".tcl",
    ".tpp",
    ".ts",
    ".tsx",
    ".v",
    ".vh",
    ".wgsl",
    ".zsh",
}
BUILD_NAMES = {
    "build",
    "build.bazel",
    "buck",
    "cmakelists.txt",
    "configure",
    "configure.ac",
    "containerfile",
    "dockerfile",
    "gemfile",
    "gnumakefile",
    "jenkinsfile",
    "justfile",
    "makefile",
    "makefile.am",
    "makefile.in",
    "meson.build",
    "meson_options.txt",
    "module.bazel",
    "rakefile",
    "sconscript",
    "sconstruct",
    "workspace",
    "workspace.bazel",
}
RUN_CONFIG_NAMES = {
    ".gitlab-ci.yml",
    ".gitlab-ci.yaml",
    ".travis.yml",
    ".travis.yaml",
    "action.yml",
    "action.yaml",
    "azure-pipelines.yml",
    "azure-pipelines.yaml",
    "bitbucket-pipelines.yml",
    "bitbucket-pipelines.yaml",
    "buildspec.yml",
    "buildspec.yaml",
    "taskfile.yml",
    "taskfile.yaml",
}
LICENSE_NAME = re.compile(r"(?:licen[cs]es?|copying|notice)(?:[._-]|$)")
MARKDOWN = MarkdownIt("commonmark")
MARKER = "sglang-code"


def executable_path(path: PurePosixPath) -> bool:
    name = path.name.lower()
    suffix = path.suffix.lower()
    return (
        suffix in SOURCE_SUFFIXES
        or (suffix == ".in" and PurePosixPath(path.stem).suffix.lower() in SOURCE_SUFFIXES)
        or name in BUILD_NAMES
        or name.startswith(("containerfile.", "dockerfile.", "makefile."))
        or suffix in {".containerfile", ".dockerfile"}
        or name in RUN_CONFIG_NAMES
        or (suffix in {".yaml", ".yml"} and path.parts[-3:-1] == (".github", "workflows"))
        or path.parent.name == ".githooks"
    )


def physical_lines(text: str) -> int:
    endings = text.count("\n") + text.count("\r") - text.count("\r\n")
    return endings + int(bool(text) and not text.endswith(("\n", "\r")))


def embedded_lines(text: str) -> int | None:
    if MARKER not in text:
        return None
    counts = [
        physical_lines(token.content)
        for token in MARKDOWN.parse(text)
        if token.type == "fence" and MARKER in token.info.split()
    ]
    return sum(counts) if counts else None


def file_text(path: PurePosixPath, data: bytes, *, source: bool) -> str | None:
    if b"\0" in data:
        if source:
            raise ValueError(f"{path}: Expected UTF-8 code without NUL bytes.")
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        if source:
            raise ValueError(f"{path}: Expected UTF-8 code.") from error
        return None


def package_scripts(text: str) -> bool:
    try:
        manifest = json.loads(text)
    except ValueError:
        return False
    scripts = manifest.get("scripts") if isinstance(manifest, dict) else None
    return isinstance(scripts, dict) and bool(scripts)


def count_file(path: PurePosixPath, data: bytes, *, executable: bool) -> int | None:
    source = executable_path(path) or data.startswith(b"#!")
    text = file_text(path, data, source=source)
    if text is None:
        return None
    if source:
        return physical_lines(text)
    name = path.name.lower()
    suffix = path.suffix.lower()
    if LICENSE_NAME.match(name) or suffix in {".license", ".licence"}:
        return None
    if executable and not suffix:
        return physical_lines(text)
    content = text.removeprefix("\ufeff")
    if name == "package.json" and package_scripts(content):
        return physical_lines(text)
    return embedded_lines(content)


def inventory(
    root: Path,
    entries: Mapping[str, tuple[bytes, bytes, bytes]],
) -> dict[str, dict[str, int]]:
    packages: dict[str, dict[str, int]] = {}
    for name, (mode, _, _) in entries.items():
        directory, _, relative = name.partition("/")
        package, separator, _ = relative.partition("/")
        if directory != "packages" or not separator:
            continue
        total = packages.setdefault(f"packages/{package}", {"code_files": 0, "physical_lines": 0})
        if mode not in {b"100644", b"100755"}:
            continue
        count = count_file(
            PurePosixPath(name), (root / name).read_bytes(), executable=mode == b"100755"
        )
        if count is not None:
            total["code_files"] += 1
            total["physical_lines"] += count
    return packages
