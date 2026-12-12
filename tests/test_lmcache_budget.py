from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from test_kvcache_lmcache import (
    ALIGN_BYTES,
    CORE_INC,
    DEFAULT_PIXI,
    GIB,
    MAX_DISK_SLOTS,
    PAGE_BYTES,
    PKG_DIR,
    SLOT_BYTES,
    _run,
    _tool,
)

if TYPE_CHECKING:
    from pathlib import Path

BUDGET_CPP = r"""
#include "sglang/kvcache_lmcache/config.h"
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc != 6) return 1;
    using namespace sglang::kvcache_lmcache;
    LmcacheConfig cfg;
    cfg.page_bytes = std::stoul(argv[2]);
    const auto available = std::stoull(argv[3]);
    const auto limit = std::stoull(argv[4]);
    const auto shm = std::stoull(argv[5]);
    try {
        if (std::string(argv[1]) == "dram") {
            cfg.dram_limit_bytes = limit;
            const auto result = dram_budget(cfg, available, shm);
            std::cout << result.mem_available_bytes << ' ' << result.shm_available_bytes << ' '
                      << result.capacity_bytes << '\n';
        } else {
            cfg.disk_limit_bytes = limit;
            const auto result = disk_budget(cfg, available);
            std::cout << result.available_bytes << ' ' << result.capacity_bytes << '\n';
        }
    } catch (const std::runtime_error& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
"""
UNLIMITED = (1 << 64) - 1
FILE_CAP = MAX_DISK_SLOTS * SLOT_BYTES
REJECTED = 2


@pytest.fixture(scope="module")
def budget_probe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    build_dir = tmp_path_factory.mktemp("lmcache_budget")
    src = build_dir / "budget.cpp"
    binary = build_dir / "budget"
    src.write_text(BUDGET_CPP, encoding="utf-8")
    _run(
        [
            _tool("g++"),
            "-std=c++23",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{CORE_INC}",
            f"-I{PKG_DIR}/include",
            src,
            PKG_DIR / "src/config.cpp",
            f"-Wl,-rpath,{DEFAULT_PIXI.parent}/lib",
            "-o",
            binary,
        ]
    )
    return binary


@pytest.mark.parametrize(
    ("memory", "shm", "limit", "capacity"),
    [
        (GIB, 58 * ALIGN_BYTES, UNLIMITED, None),
        (GIB, 59 * ALIGN_BYTES, UNLIMITED, SLOT_BYTES),
        (2 * SLOT_BYTES - 1, GIB, UNLIMITED, None),
        (2 * (SLOT_BYTES + ALIGN_BYTES) - 1, GIB, UNLIMITED, SLOT_BYTES),
        (GIB, GIB, SLOT_BYTES + ALIGN_BYTES - 1, SLOT_BYTES),
        (UNLIMITED, 20 * (GIB - ALIGN_BYTES), UNLIMITED, 19 * (GIB - ALIGN_BYTES)),
        (UNLIMITED, 21 * GIB, UNLIMITED, 20 * GIB),
    ],
)
def test_aligned_dram_headroom(
    budget_probe: Path, memory: int, shm: int, limit: int, capacity: int | None
) -> None:
    args = [budget_probe, "dram", str(PAGE_BYTES), str(memory), str(limit), str(shm)]
    result = _run(args, check=False)
    if capacity is None:
        assert result.returncode == REJECTED
        assert "insufficient" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert [int(field) for field in result.stdout.split()] == [memory, shm, capacity]


@pytest.mark.parametrize(
    ("page", "available", "limit", "capacity"),
    [
        (PAGE_BYTES, 2 * SLOT_BYTES - 1, UNLIMITED, None),
        (PAGE_BYTES, 2 * SLOT_BYTES, UNLIMITED, SLOT_BYTES),
        (PAGE_BYTES, UNLIMITED, 2 * SLOT_BYTES - 1, SLOT_BYTES),
        (PAGE_BYTES, 2 * FILE_CAP - 1, UNLIMITED, FILE_CAP - SLOT_BYTES),
        (PAGE_BYTES, UNLIMITED, UNLIMITED, FILE_CAP),
        (ALIGN_BYTES + 1, UNLIMITED, UNLIMITED, MAX_DISK_SLOTS * 2 * ALIGN_BYTES),
    ],
)
def test_disk_limit_counts_aligned_files(
    budget_probe: Path, page: int, available: int, limit: int, capacity: int | None
) -> None:
    args = [budget_probe, "disk", str(page), str(available), str(limit), "0"]
    result = _run(args, check=False)
    if capacity is None:
        assert result.returncode == REJECTED
        assert "insufficient" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert [int(field) for field in result.stdout.split()] == [available, capacity]
