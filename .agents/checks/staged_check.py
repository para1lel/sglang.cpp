from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType


FIXTURE_LIMIT_MIB = 25


def git(root, arguments, environment, required=True, input_data=None):
    result = subprocess.run(
        ["git", "--no-replace-objects", "--no-optional-locks", "-C", str(root), *arguments],
        env=environment, capture_output=True, check=False, input=input_data,
    )
    if required and result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def read_tree(
    root: Path,
    revision: str,
    environment: dict[str, str],
) -> dict[str, tuple[bytes, bytes, bytes]]:
    listing = git(root, ["ls-tree", "-r", "-z", revision], environment)
    entries = {}
    for record in listing.split(b"\0"):
        if not record:
            continue
        metadata, raw_path = record.split(b"\t", 1)
        mode, kind, object_id = metadata.split()
        name = os.fsdecode(raw_path)
        parts = PurePosixPath(name).parts
        if PurePosixPath(name).is_absolute() or PureWindowsPath(name).drive:
            raise ValueError("An indexed path is absolute.")
        if ".." in parts or ".git" in parts or "\\" in name:
            raise ValueError(f"An indexed path is unsafe: {name!r}")
        entries[name] = (mode, kind, object_id)
    return entries


def freeze(root, temporary):
    environment = os.environ.copy()
    if environment.get("GIT_INDEX_FILE"):
        selected = Path(environment["GIT_INDEX_FILE"])
        environment["GIT_INDEX_FILE"] = str(selected if selected.is_absolute() else root / selected)
    environment["GIT_OPTIONAL_LOCKS"] = "0"
    environment["GIT_NO_REPLACE_OBJECTS"] = "1"
    head = git(root, ["rev-parse", "--verify", "HEAD"], environment, required=False)
    head = head.strip().decode("ascii")
    value = git(root, ["rev-parse", "--git-path", "index"], environment)
    path = Path(os.fsdecode(value).rstrip("\n"))
    index = path if path.is_absolute() else root / path
    original = index.read_bytes() if index.exists() else None
    frozen = temporary / "index"
    if original is not None:
        frozen.write_bytes(original)
    environment["GIT_INDEX_FILE"] = str(frozen)
    value = git(root, ["rev-parse", "--git-path", "objects"], environment)
    object_path = Path(os.fsdecode(value).rstrip("\r\n"))
    object_path = object_path if object_path.is_absolute() else root / object_path
    objects = temporary / "objects"
    (objects / "info").mkdir(parents=True)
    (objects / "info/alternates").write_bytes(
        (object_path.resolve().as_posix() + "\n").encode("utf-8")
    )
    environment["GIT_OBJECT_DIRECTORY"] = str(objects)
    tree = git(root, ["write-tree"], environment).strip()
    entries = read_tree(root, tree.decode("ascii"), environment)
    base = head or git(
        root,
        ["hash-object", "-t", "tree", "-w", "--stdin"],
        environment,
        input_data=b"",
    ).strip().decode("ascii")
    changed = git(
        root,
        ["diff", "--cached", "--name-only", "--no-renames", "-z", base, "--"],
        environment,
    )
    changed = [os.fsdecode(name) for name in changed.split(b"\0") if name]
    return entries, changed, environment, index, original, head


def read_blob(reader, destination, size, expected):
    algorithm = "sha1" if len(expected) == 40 else "sha256"
    identity = hashlib.new(algorithm, f"blob {size}\0".encode("ascii"))
    with destination.open("wb") as output:
        remaining = size
        while remaining:
            chunk = reader.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError("Git returned an incomplete staged blob.")
            identity.update(chunk)
            output.write(chunk)
            remaining -= len(chunk)
    if reader.read(1) != b"\n" or identity.hexdigest().encode("ascii") != expected:
        raise ValueError("The staged blob does not match its recorded object identity.")


def validate_plugin_entries(entries: dict[str, tuple[bytes, bytes, bytes]]) -> None:
    for name, (mode, _, _) in entries.items():
        if mode in {b"120000", b"160000"} and (name == "packages" or name.startswith("packages/")):
            raise ValueError(
                f"{name}: Stage plugin content as regular files. "
                "Symlinks and gitlinks are unsupported."
            )


def apply_staged_mode(snapshot: Path, destination: Path, mode: bytes) -> None:
    if mode == b"120000":
        target = destination.read_text(encoding="utf-8")
        if not (destination.parent / target).resolve().is_relative_to(snapshot):
            raise ValueError("An indexed symlink leaves the snapshot.")
        destination.unlink()
        destination.symlink_to(target)
    elif mode == b"100755":
        destination.chmod(0o755)


def materialize(root, snapshot, entries, environment):
    with subprocess.Popen(
        ["git", "--no-replace-objects", "-C", str(root), "cat-file", "--batch"],
        env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as process:
        try:
            for name, (mode, kind, object_id) in entries.items():
                fixture = name.startswith("fixtures/")
                if name.endswith(".sqlite") and not fixture:
                    raise ValueError(f"{name}: Stage SQLite files under fixtures/.")
                if fixture and mode not in {b"100644", b"100755"}:
                    raise ValueError(f"{name}: Stage fixtures as regular files.")
                destination = snapshot / name
                if not destination.resolve().is_relative_to(snapshot):
                    raise ValueError("An indexed resource leaves the snapshot.")
                if mode == b"160000":
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                if mode not in {b"100644", b"100755", b"120000"} or kind != b"blob":
                    raise ValueError("The selected index has an unsupported entry.")
                destination.parent.mkdir(parents=True, exist_ok=True)
                process.stdin.write(object_id + b"\n")
                process.stdin.flush()
                header = process.stdout.readline().split()
                if len(header) != 3 or header[:2] != [object_id, b"blob"]:
                    raise ValueError(f"Git could not read a staged blob: {name!r}")
                size = int(header[2])
                if fixture and size > FIXTURE_LIMIT_MIB * 1024 * 1024:
                    raise ValueError(
                        f"{name}: Fixture exceeds the {FIXTURE_LIMIT_MIB} MiB limit ({size} bytes)."
                    )
                read_blob(process.stdout, destination, size, object_id)
                apply_staged_mode(snapshot, destination, mode)
        finally:
            process.stdin.close()
            process.stdout.close()
        if process.wait():
            raise ValueError("Git could not export the selected index.")


def snapshot_environment():
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def shared_change(name):
    path = PurePosixPath(name)
    rules = {
        "AGENTS.md", "docs/code-standards.md", "docs/requirements.md",
        ".agents/gates.json",
    }
    configuration = {
        ".editorconfig", ".pre-commit-config.yaml", "pyproject.toml", "setup.cfg", "tox.ini",
    }
    requirements = path.name.startswith("requirements") and path.suffix in {".txt", ".in"}
    return (
        name in rules or path.name in configuration or requirements
        or name.startswith(".githooks/")
        or name.startswith("skills/inject-mode/scripts/")
        or name.startswith(".agents/checks/")
    )


def selected_helper(root: Path, snapshot: Path, name: str) -> ModuleType:
    source = Path(__file__).resolve().with_name(f"{name}.py")
    if source.is_relative_to(root):
        source = snapshot / source.relative_to(root)
    if not source.is_file():
        raise ValueError(f"Stage {name}.py before using the repository gate.")
    specification = importlib.util.spec_from_file_location(f"snapshot_{name}", source)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def snapshot_repository(root, snapshot, entries, environment, head):
    clean = snapshot_environment()
    object_format = git(root, ["rev-parse", "--show-object-format"], environment).strip()
    git(snapshot, ["init", "--quiet", "--object-format=" + object_format.decode("ascii")], clean)
    object_path = Path(os.fsdecode(git(root, ["rev-parse", "--git-path", "objects"], environment)))
    object_path = Path(str(object_path).rstrip("\r\n"))
    object_path = object_path if object_path.is_absolute() else root / object_path
    alternates = snapshot / ".git/objects/info/alternates"
    alternates.write_bytes((object_path.resolve().as_posix() + "\n").encode("utf-8"))
    listing = b"".join(
        mode + b" " + identity + b"\t" + os.fsencode(name) + b"\0"
        for name, (mode, _, identity) in entries.items()
    )
    git(snapshot, ["update-index", "-z", "--index-info"], clean, input_data=listing)
    if head:
        git(snapshot, ["update-ref", "HEAD", head], clean)


def prepare_checker(root: Path, snapshot: Path, temporary: Path) -> Path:
    source = Path(__file__).resolve().parent
    helpers = (
        ("check_rules.py", "the rule checker"),
        ("function_spans.py", "function_spans.py"),
        ("comment_rules.py", "the comment rules"),
        ("native_tokens.py", "native_tokens.py"),
        ("tool_process.py", "tool_process.py"),
        ("gate_config.py", "the gate's helper"),
    )
    if source.is_relative_to(root):
        directory = snapshot / source.relative_to(root)
        for name, label in helpers:
            if not (directory / name).is_file():
                raise ValueError(f"Stage {label} before using the repository gate.")
    else:
        directory = temporary
        for name, _ in helpers:
            shutil.copyfile(source / name, directory / name)
    return directory / "check_rules.py"


def check_plugin_lines(
    root: Path,
    snapshot: Path,
    entries: dict[str, tuple[bytes, bytes, bytes]],
    *,
    report: bool,
) -> int:
    plugin_lines = selected_helper(root, snapshot, "plugin_lines")
    packages = plugin_lines.inventory(snapshot, entries)
    if report:
        print(
            json.dumps(
                {"limit": plugin_lines.LIMIT, "packages": packages}, indent=2, sort_keys=True
            )
        )
    over_limit = False
    for name, totals in packages.items():
        lines = totals["physical_lines"]
        if lines > plugin_lines.LIMIT:
            over_limit = True
            print(
                f"{name}: {lines} physical code lines exceed the {plugin_lines.LIMIT}-line limit.",
                file=sys.stderr,
            )
    return int(over_limit)


def verify_selection(
    root: Path,
    index: Path,
    original: bytes | None,
    head: str,
    environment: dict[str, str],
) -> None:
    current = index.read_bytes() if index.exists() else None
    if current != original:
        raise ValueError("The caller's index changed during verification.")
    current_head = git(root, ["rev-parse", "--verify", "HEAD"], environment, required=False)
    if current_head.strip().decode("ascii") != head:
        raise ValueError("HEAD changed during verification.")


def run(root: Path, *, report: bool = False) -> int:
    with tempfile.TemporaryDirectory(prefix="meta-harness-staged-") as directory:
        temporary = Path(directory).resolve()
        if not temporary.is_relative_to(Path(tempfile.gettempdir()).resolve()):
            raise ValueError("The temporary snapshot leaves its selected directory.")
        entries, changed, environment, index, original, head = freeze(root, temporary)
        validate_plugin_entries(entries)
        snapshot = temporary / "source"
        snapshot.mkdir()
        materialize(root, snapshot, entries, environment)
        status = check_plugin_lines(root, snapshot, entries, report=report)
        if status or report:
            verify_selection(root, index, original, head, environment)
            return status
        gate_config = selected_helper(root, snapshot, "gate_config")
        configuration = gate_config.load(snapshot)
        if head:
            previous = git(
                root,
                ["show", f"{head}:{gate_config.CONFIG_PATH}"],
                environment,
                required=False,
            )
            gate_config.baseline_unchanged(configuration, previous)
        clean_environment = snapshot_environment()
        snapshot_repository(root, snapshot, entries, environment, head)
        selected_checker = prepare_checker(root, snapshot, temporary)
        full = any(
            shared_change(name) or gate_config.matches(
                name, configuration.get("shared_paths", [])
            )
            for name in changed
        )
        selection = temporary / "selection.json"
        selection.write_text(json.dumps({
            "files": sorted(entries), "changed": changed, "full": full,
        }), encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-I", str(selected_checker), "check", str(snapshot),
             "--selection", str(selection)],
            cwd=snapshot, env=clean_environment, check=False,
        )
        package = snapshot / ("skills" if (snapshot / "skills").is_dir() else ".agents/skills")
        resources_changed = full or any(
            name.startswith(("skills/", ".agents/skills/")) for name in changed
        )
        if result.returncode == 0 and resources_changed and any(package.glob("*/SKILL.md")):
            result = subprocess.run(
                [sys.executable, "-I", str(selected_checker), "package", str(package),
                 "--policy-root", str(snapshot)],
                cwd=snapshot, env=clean_environment, check=False,
            )
        if result.returncode == 0:
            gate_config.run_checks(snapshot, configuration, changed, full)
        verify_selection(root, index, original, head, environment)
        return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Examine a fixed, selected Git index.")
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--plugin-lines", action="store_true", help="Report staged plugin sizes.")
    arguments = parser.parse_args()
    try:
        return run(Path(arguments.root).resolve(), report=arguments.plugin_lines)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
