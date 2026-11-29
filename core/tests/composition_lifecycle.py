from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import TracebackType

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".agents/checks"))
from tool_process import run_executable, start_executable

HERE = Path(__file__).resolve().parent
Selection = dict[str, str]


def compile_library(
    directory: Path,
    include_dir: Path,
    name: str,
    version: str,
    definitions: list[str],
) -> Selection:
    archive = directory / f"lib{name}-{version}.so"
    command = [
        *shlex.split(os.environ.get("CC", "cc")),
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        "-fvisibility=hidden",
        "-pthread",
        "-I",
        str(include_dir),
        f'-DPACKAGE_VERSION="{version}"',
        *definitions,
    ]
    command.extend(
        [
            str(HERE / f"composition_{name}.c"),
            str(HERE / "composition_fixture.c"),
            "-o",
            str(archive),
        ]
    )
    run_executable(command, check=True)
    return {"path": archive.name, "name": name, "version": version}


class Host:
    def __init__(
        self,
        server: Path,
        directory: Path,
        packages: list[Selection],
        *,
        watch_fatal: bool = False,
    ) -> None:
        self.controls = directory / "controls"
        self.controls.mkdir()
        self.manifest = directory / "runtime.json"
        self.events = directory / "events"
        self.stderr = directory / "stderr"
        self.write_manifest(packages)
        command = [
            str(server),
            "--plugin-manifest",
            str(self.manifest),
            "--",
            str(self.events),
            str(self.controls),
            "--help",
            "--watch-fatal" if watch_fatal else "--fixture",
        ]
        env = {
            **os.environ,
            "SGLANG_FIXTURE_EVENTS": str(self.events),
            "SGLANG_FIXTURE_CONTROLS": str(self.controls),
        }
        with self.stderr.open("w", encoding="utf-8") as log:
            self.process = start_executable(command, env=env, stderr=log)
        self.offset = 0

    def __enter__(self) -> Host:
        return self

    def __exit__(
        self,
        _type: type[BaseException] | None,
        _error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=3)

    def write_manifest(
        self,
        packages: list[Selection],
        coordinator: str | None = "coordinator",
    ) -> None:
        document: dict[str, list[Selection] | str] = {"plugins": packages}
        if coordinator is not None:
            document["coordinator"] = coordinator
        pending = self.manifest.with_suffix(".pending")
        pending.write_text(json.dumps(document), encoding="utf-8")
        pending.replace(self.manifest)

    def update(self, packages: list[Selection], coordinator: str | None = "coordinator") -> None:
        self.write_manifest(packages, coordinator)
        self.process.send_signal(signal.SIGHUP)

    def trigger(self, name: str) -> None:
        (self.controls / name).touch()

    def read_events(self) -> list[str]:
        if self.events.exists():
            return self.events.read_text(encoding="utf-8").splitlines()
        return []

    def wait_until(self, predicate: Callable[[], bool]) -> None:
        deadline = time.monotonic() + 4
        while not predicate():
            if time.monotonic() > deadline or self.process.poll() is not None:
                raise AssertionError(
                    f"Host exited or timed out with {self.process.poll()}. "
                    f"Events: {self.read_events()!r}\n{self.stderr.read_text(encoding='utf-8')}"
                )
            time.sleep(0.005)

    def expect(self, *expected: str) -> None:
        end = self.offset + len(expected)
        self.wait_until(lambda: len(self.read_events()) >= end)
        actual = self.read_events()[self.offset : end]
        assert actual == list(expected), (actual, expected)
        self.offset = end

    def expect_error(self, message: str) -> None:
        self.wait_until(lambda: message in self.stderr.read_text(encoding="utf-8"))

    def finish(self, status: int, *expected: str) -> str:
        actual = self.process.wait(timeout=4)
        log = self.stderr.read_text(encoding="utf-8")
        assert actual == status, (actual, status, log)
        self.expect(*expected)
        assert len(self.read_events()) == self.offset, self.read_events()[self.offset :]
        return log


def exercise_replacement(
    server: Path,
    directory: Path,
    coordinators: list[Selection],
    values: list[Selection],
) -> None:
    first, second = coordinators
    value, replacement = values
    with Host(server, directory, [first, value]) as host:
        host.expect("start coordinator 1.0.0", "start value 1.0.0", "after coordinator 1.0.0 10 1")
        host.update([first, value], "value")
        host.expect_error("Coordinator must provide sglang.lifecycle 1.0.0: value")
        host.trigger("reject-before")
        host.update([first, replacement])
        host.expect("before-reject coordinator 1.0.0 10")
        host.expect_error("Coordinator before_change failed: fixture before rejection")
        host.update([first, replacement])
        host.expect(
            "before coordinator 1.0.0 0 10",
            "stop value 1.0.0",
            "cleanup value 1.0.0",
            "start value 1.1.0",
            "after coordinator 1.0.0 20 2",
        )
        host.update([second, replacement])
        host.expect(
            "before coordinator 1.0.0 0 20",
            "stop coordinator 1.0.0",
            "start coordinator 2.0.0",
            "after coordinator 2.0.0 20 3",
        )
        host.update([second])
        host.expect(
            "before coordinator 2.0.0 0 20",
            "stop value 1.1.0",
            "cleanup value 1.1.0",
            "after coordinator 2.0.0 -1 4",
        )
        host.update([], None)
        host.expect("before coordinator 2.0.0 0 -1", "stop coordinator 2.0.0")
        host.update([first])
        host.expect("start coordinator 1.0.0", "after coordinator 1.0.0 -1 6")
        host.process.send_signal(signal.SIGTERM)
        assert host.finish(0, "before coordinator 1.0.0 1 -1", "stop coordinator 1.0.0")


def exercise_recovery(
    server: Path,
    directory: Path,
    coordinators: list[Selection],
    values: list[Selection],
) -> None:
    first, second = coordinators
    value, replacement = values
    with Host(server, directory, [first, value]) as host:
        host.expect("start coordinator 1.0.0", "start value 1.0.0", "after coordinator 1.0.0 10 1")
        host.trigger("reject-after")
        host.update([second, replacement])
        host.expect(
            "before coordinator 1.0.0 0 10",
            "stop value 1.0.0",
            "cleanup value 1.0.0",
            "stop coordinator 1.0.0",
            "start coordinator 2.0.0",
            "start value 1.1.0",
            "after-reject coordinator 2.0.0 20",
            "before coordinator 2.0.0 0 20",
            "stop value 1.1.0",
            "cleanup value 1.1.0",
            "stop coordinator 2.0.0",
            "start coordinator 1.0.0",
            "start value 1.0.0",
            "after coordinator 1.0.0 10 2",
        )
        host.expect_error("Coordinator after_change failed: fixture after rejection")
        host.trigger("reject-cleanup")
        host.update([first, replacement])
        host.expect(
            "before coordinator 1.0.0 0 10", "stop value 1.0.0", "cleanup-reject value 1.0.0"
        )
        host.expect_error("value cleanup failed: fixture cleanup rejection")
        host.trigger("reject-start")
        host.update([first, replacement])
        host.expect("cleanup value 1.0.0", "start value 1.0.0")
        host.expect_error("value start failed: fixture start rejection")
        host.update([first, replacement])
        host.expect(
            "stop value 1.0.0",
            "cleanup value 1.0.0",
            "stop coordinator 1.0.0",
            "start coordinator 1.0.0",
            "start value 1.1.0",
            "after coordinator 1.0.0 20 3",
        )
        host.trigger("reject-start")
        host.update([first, value])
        host.expect(
            "before coordinator 1.0.0 0 20",
            "stop value 1.1.0",
            "cleanup value 1.1.0",
            "start value 1.0.0",
            "stop value 1.0.0",
            "cleanup value 1.0.0",
            "start value 1.1.0",
            "after coordinator 1.0.0 20 4",
        )
        host.process.send_signal(signal.SIGINT)
        host.finish(
            0,
            "before coordinator 1.0.0 1 20",
            "stop value 1.1.0",
            "cleanup value 1.1.0",
            "stop coordinator 1.0.0",
        )


def exercise_dependency(
    server: Path,
    directory: Path,
    coordinator: Selection,
    values: list[Selection],
) -> None:
    value, replacement = values
    with Host(server, directory, [coordinator, value]) as host:
        host.expect(
            "start value 1.0.0",
            "bind coordinator 10",
            "start coordinator 1.0.0",
            "after coordinator 1.0.0 10 1",
        )
        host.update([coordinator])
        host.expect_error("coordinator requires unambiguous capability fixture.value ^1.0.0")
        host.update([coordinator, replacement])
        host.expect(
            "before coordinator 1.0.0 0 10",
            "unbind coordinator 10",
            "stop coordinator 1.0.0",
            "stop value 1.0.0",
            "cleanup value 1.0.0",
            "start value 1.1.0",
            "bind coordinator 20",
            "start coordinator 1.0.0",
            "after coordinator 1.0.0 20 2",
        )
        host.process.send_signal(signal.SIGTERM)
        host.finish(
            0,
            "before coordinator 1.0.0 1 20",
            "unbind coordinator 20",
            "stop coordinator 1.0.0",
            "stop value 1.1.0",
            "cleanup value 1.1.0",
        )


def exercise_fatal(server: Path, directory: Path, coordinator: Selection) -> None:
    with Host(server, directory, [coordinator], watch_fatal=True) as host:
        host.expect("start coordinator 1.0.0", "after coordinator 1.0.0 -1 1")
        host.trigger("fatal")
        assert host.process.wait(timeout=4) == 1
        events = host.read_events()[host.offset :]
        assert events[-1] == "stop coordinator 1.0.0", events
        assert sorted(events[:-1]) == [
            "before coordinator 1.0.0 1 -1",
            "worker-return coordinator 1.0.0",
        ], events
        error = host.stderr.read_text(encoding="utf-8")
        assert "Plugin fatal error: fixture asynchronous fatal" in error
        assert "fixture second fatal" not in error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--include-dir", type=Path, default=HERE.parent / "include")
    args = parser.parse_args()
    server = args.server.resolve()
    help_result = run_executable([server, "--help"], check=True, capture_output=True, text=True)
    assert "[--plugin-manifest PATH] [--] [package options]" in help_result.stdout
    with tempfile.TemporaryDirectory(prefix="sglang-composition-") as temporary:
        root = Path(temporary)
        for label in ("replacement", "recovery", "dependency", "fatal"):
            directory = root / label
            directory.mkdir()
            coordinators = [
                compile_library(
                    directory,
                    args.include_dir,
                    "coordinator",
                    version,
                    [f"-DREQUIRE_VALUE={int(label == 'dependency')}"],
                )
                for version in ("1.0.0", "2.0.0")
            ]
            if label == "fatal":
                exercise_fatal(server, directory, coordinators[0])
                continue
            values = [
                compile_library(directory, args.include_dir, "value", version, [f"-DVALUE={value}"])
                for version, value in (("1.0.0", 10), ("1.1.0", 20))
            ]
            if label == "dependency":
                exercise_dependency(server, directory, coordinators[0], values)
            else:
                test = exercise_replacement if label == "replacement" else exercise_recovery
                test(server, directory, coordinators, values)
    print("CPU composition lifecycle passed")


if __name__ == "__main__":
    main()
