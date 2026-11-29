# Bounded JSON Schema constraints

Use the setup from the [native constraint runbook](README.md), including its `build_cpu_probes`
function and `build`, `checkpoint`, `model_tests`, `tests`, `server`, and `evidence` variables.
The Python `jsonschema` package supplies the Draft 2020-12 oracle. Version 4.26.0 is required
in the test environment.

For the cache case, set `LMCACHE_SOCKET` to the absolute socket path of an isolated, ready
[LMCache daemon on the same B200](../../../sequence-cache/docs/serving/lmcache.md#start-the-daemon).
The [B200 backend](../../../model-qwen-decoder/src/runtime/backend/cuda_backend_policy.cpp#L25)<!-- prefix: "backend.tens" -->
selects Tensor Core prefill automatically.

```bash
build_cpu_probes -schema -DSGLANG_CHECK_JSON_SCHEMA
"$evidence/mtp-guard-schema" "$checkpoint/tokenizer.json"
python "$model_tests/schema_oracle.py" "$evidence/token-probe-schema" \
    "$checkpoint/tokenizer.json" "$evidence/schema-masks"
python "$tests/schema_http.py" "$server" "$checkpoint" "$evidence/schema-serial"
python "$tests/schema_http.py" "$server" "$checkpoint" "$evidence/schema-eager" --eager
python "$tests/schema_http.py" "$server" "$checkpoint" "$evidence/schema-graph" \
    --width 4 --graph --mtp 1
python "$tests/schema_integration.py" "$server" "$checkpoint" "$evidence/schema-depth-serial" \
    --mtp 1
python "$tests/schema_integration.py" "$server" "$checkpoint" "$evidence/schema-depth-mixed" \
    --width 4 --graph --mtp 1
python "$tests/schema_integration.py" "$server" "$checkpoint" "$evidence/schema-tensor-prefix" \
    --width 4 --graph --lmcache-socket "$LMCACHE_SOCKET"
```

The checks validate values with the independent evaluator and verify compact
serialization, key order and unique keys independently. The finite token
oracle compares eligible IDs before each staged token, and the HTTP test
compares full JSON and SSE transcripts. The serial scripts also accept the
media fixture flags from the regex test.
