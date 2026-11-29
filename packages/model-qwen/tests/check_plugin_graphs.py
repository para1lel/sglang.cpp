"""Check the graph nodes from one profiled Blackwell operator replacement."""

import argparse
import importlib
import json
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".agents" / "checks"))
run_executable = importlib.import_module("tool_process").run_executable

EXPECTED_GRAPHS = 2
GRAPH_KERNELS = """
SELECT k.start, k.end, k.deviceId, k.contextId, k.globalPid, k.graphId, k.graphNodeId,
       k.sourceGraphId, k.sourceGraphNodeId, k.correlationId, n.value, mangled.value AS symbol,
       r.start AS launch_start, r.end AS launch_end, r.globalTid AS launch_thread
FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
JOIN StringIds AS n ON n.id = k.demangledName
JOIN StringIds AS mangled ON mangled.id = k.mangledName
JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS r ON r.correlationId = k.correlationId
JOIN StringIds AS launch ON launch.id = r.nameId
WHERE instr(n.value, 'sglang_sm100_kernels::') > 0
  AND instr(n.value, 'bf16_lm_head_pair_kernel(') > 0
  AND k.graphId > 0 AND k.graphNodeId > 0
  AND launch.value LIKE 'cudaGraphLaunch%' AND r.returnValue = 0
ORDER BY k.start
"""
EMBEDDINGS = """
SELECT k.start, k.end, k.deviceId, k.contextId, k.globalPid, k.correlationId, n.value,
       mangled.value AS symbol
FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
JOIN StringIds AS n ON n.id = k.demangledName
JOIN StringIds AS mangled ON mangled.id = k.mangledName
WHERE instr(n.value, 'sglang_sm100_kernels::') > 0
  AND (instr(n.value, '::embedding_kernel<') > 0
       OR instr(n.value, '::embedding_rows_kernel<') > 0)
  AND coalesce(k.graphId, 0) = 0
ORDER BY k.start
"""
GRAPH_APIS = """
SELECT r.start, r.end, r.returnValue, n.value
FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
JOIN StringIds AS n ON n.id = r.nameId
WHERE n.value LIKE 'cudaGraphExecDestroy%' OR n.value LIKE 'cudaGraphInstantiate%'
ORDER BY r.start
"""
GRAPH_EVENTS = """
SELECT g.start, g.graphId, g.graphNodeId, g.originalGraphNodeId, n.value
FROM CUDA_GRAPH_NODE_EVENTS AS g
JOIN StringIds AS n ON n.id = g.nameId
WHERE g.originalGraphNodeId IS NOT NULL
ORDER BY g.start
"""


def rows(database: sqlite3.Connection, statement: str) -> list[dict]:
    return [dict(row) for row in database.execute(statement)]


def check(trace: Path, evidence: Path, old_operator: Path, new_operator: Path) -> None:
    with closing(sqlite3.connect(f"{trace.resolve(strict=True).as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        kernels = rows(db, GRAPH_KERNELS)
        embeddings = rows(db, EMBEDDINGS)
        graph_calls = rows(db, GRAPH_APIS)
        events = rows(db, GRAPH_EVENTS)
    assert len({(row["globalPid"], row["deviceId"], row["contextId"]) for row in kernels}) == 1
    graph_ids = list(dict.fromkeys(row["graphId"] for row in kernels))
    assert len(graph_ids) == EXPECTED_GRAPHS, graph_ids
    old_graph, new_graph = graph_ids
    old = [row for row in kernels if row["graphId"] == old_graph]
    new = [row for row in kernels if row["graphId"] == new_graph]
    assert len({row["correlationId"] for row in old}) == len(old)
    assert len({row["correlationId"] for row in new}) == len(new)
    old_end = max(row["end"] for row in old)
    new_start = min(row["launch_start"] for row in new)
    boundary = [row for row in graph_calls if old_end <= row["start"] <= row["end"] <= new_start]
    destruction = graph_call(boundary, "cudaGraphExecDestroy")
    instantiation = graph_call(boundary, "cudaGraphInstantiate")
    assert destruction["end"] < instantiation["start"], boundary
    scalar = embedding_variant(embeddings, 1)
    paired = embedding_variant(embeddings, 2)
    assert len(scalar) + len(paired) == len(embeddings), embeddings
    assert max(row["end"] for row in scalar) < destruction["start"], scalar
    assert min(row["start"] for row in paired) > destruction["end"], paired
    old_image = operator_image(old_operator, old + scalar)
    new_image = operator_image(new_operator, new + paired)
    assert set(old_image["symbols"]).isdisjoint(new_image["symbols"]), (old_image, new_image)
    nodes = {(row["graphId"], row["graphNodeId"]): row for row in events}
    graph_nodes = [
        nodes[key] for key in sorted({(row["graphId"], row["graphNodeId"]) for row in kernels})
    ]
    receipt = {
        "captured_operator_source": "packages/ops-sm100/src/text_decode_bandwidth.cu",
        "embedding_source": "packages/ops-sm100/src/embedding.cu",
        "old": {"graph": old_graph, "kernels": old, "scalar_embeddings": scalar, **old_image},
        "new": {"graph": new_graph, "kernels": new, "paired_embeddings": paired, **new_image},
        "destroy": destruction,
        "instantiate": instantiation,
        "nodes": graph_nodes,
    }
    evidence.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"PASS captured operator graph {old_graph} destroyed and replaced by {new_graph}")
    print(f"PASS scalar and paired prefill dispatch ({len(scalar)} and {len(paired)} kernels)")


def graph_call(calls: list[dict], name: str) -> dict:
    matches = [row for row in calls if row["value"].startswith(name) and row["returnValue"] == 0]
    assert len(matches) == 1, (name, calls)
    return matches[0]


def embedding_variant(kernels: list[dict], width: int) -> list[dict]:
    variant = re.compile(rf"embedding(?:_rows)?_kernel<\s*(?:\(int\)\s*)?{width}\s*>")
    matches = [row for row in kernels if variant.search(row["value"])]
    assert matches, (width, kernels)
    return matches


def operator_image(dso: Path, kernels: list[dict]) -> dict:
    dso = dso.resolve(strict=True)
    dumped = run_executable(
        ["cuobjdump", "--dump-elf-symbols", dso], capture_output=True, text=True, check=True
    )
    image = {line.split()[-1] for line in dumped.stdout.splitlines() if "STO_ENTRY" in line}
    symbols = {row["symbol"] for row in kernels}
    assert symbols.issubset(image), (dso, symbols - image)
    return {"image": str(dso), "symbols": sorted(symbols)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--old-operator", required=True, type=Path)
    parser.add_argument("--new-operator", required=True, type=Path)
    args = parser.parse_args()
    check(args.trace, args.evidence, args.old_operator, args.new_operator)


if __name__ == "__main__":
    main()
