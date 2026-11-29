# API protocols development lessons

## L008 · Buffered tokens suppress SSE keepalives

A pending decode step can buffer IDs without sending SSE data. Measure the 15-second deadline from the last successful write. The archived B200 probe stalled 18.349 seconds before the fix and sent a comment at 15.006 seconds after it. [corrected writer](http-server.md#completion-streams) · [Frozen wire controls](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/lessons.md#l008--buffered-tokens-suppress-sse-keepalives)

Run the scripted CPU regression from the repository root in the managed environment. Set `out` to an existing output directory and `checkpoint` to the local Qwen3.8-27B-FP8 checkpoint. Use a fresh `$out/keepalive` directory. [Scripted regression](../tests/text/check_stream_keepalive_cpu.py#L97)<!-- prefix: "def main() -" -->

```bash
bash packages/api-protocols/tests/text/build_chat_cpu.sh "$PWD" - "$out/chat-cpu"
python3 -IB packages/api-protocols/tests/text/check_stream_keepalive_cpu.py \
    --binary "$out/chat-cpu" --checkpoint "$checkpoint" --evidence "$out/keepalive"
```

The scripted clock advances three seconds per step. Text and chat must send two comments, including one after visible data resets the deadline, and match role, content, finish, usage, and `[DONE]`.
