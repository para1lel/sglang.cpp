from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import IO, Unpack


class ProcessOptions(TypedDict, total=False):
    cwd: str | os.PathLike[str] | None
    env: Mapping[str, str] | None
    stdin: int | IO[str] | IO[bytes] | None
    stdout: int | IO[str] | IO[bytes] | None
    stderr: int | IO[str] | IO[bytes] | None
    text: bool
    encoding: str | None
    start_new_session: bool
    pass_fds: Sequence[int]


class RunOptions(ProcessOptions, total=False):
    capture_output: bool
    input: str | bytes | None
    timeout: float | None
    check: bool


def _resolve_executable(
    command: Sequence[str | os.PathLike[str]],
    cwd: str | os.PathLike[str] | None,
    env: Mapping[str, str] | None,
) -> Path:
    program = os.fspath(command[0])
    directory = Path.cwd() if cwd is None else Path(cwd)
    if os.sep in program or (os.altsep is not None and os.altsep in program):
        executable = directory / program
        if executable.is_file() and os.access(executable, os.X_OK):
            return executable.resolve()
    else:
        search_path = os.pathsep.join(str(directory / entry) for entry in os.get_exec_path(env))
        discovered = shutil.which(program, path=search_path)
        if discovered is not None:
            return Path(discovered).resolve()
    raise FileNotFoundError(f"Cannot find executable {program!r} in {directory}")


def start_executable(
    command: Sequence[str | os.PathLike[str]], **options: Unpack[ProcessOptions]
) -> subprocess.Popen[str] | subprocess.Popen[bytes]:
    executable = _resolve_executable(command, options.get("cwd"), options.get("env"))
    return subprocess.Popen(command, executable=executable, shell=False, **options)


def run_executable(
    command: Sequence[str | os.PathLike[str]], **options: Unpack[RunOptions]
) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
    executable = _resolve_executable(command, options.get("cwd"), options.get("env"))
    check = options.pop("check", False)
    return subprocess.run(command, executable=executable, shell=False, check=check, **options)


def invoke(
    command: list[str],
    root: Path,
    source: bytes | None = None,
    *,
    merge_stderr: bool = False,
    timeout: int = 30,
) -> subprocess.CompletedProcess[bytes]:
    executable = shutil.which(command[0])
    if executable is None:
        raise FileNotFoundError(f"Install the pinned gate dependency {command[0]} from AGENTS.md.")
    environment = None
    if command[:2] == ["ruff", "check"] and "RUFF_OUTPUT_FILE" in os.environ:
        environment = os.environ.copy()
        del environment["RUFF_OUTPUT_FILE"]
    return subprocess.run(
        [str(Path(executable).resolve()), *command[1:]],
        cwd=root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
        input=source,
        timeout=timeout,
        check=False,
    )
