import argparse
import http.client
import json
import re
import sys
from collections import Counter
from contextlib import closing
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from collections.abc import Mapping
    from urllib.parse import SplitResult

SYSTEM_PROMPT = (
    "请用中文回答\uff0c面向没有专业背景的读者。每次用一到两段简明解释\uff0c可以举一个日常例子。"
)
TOPICS = (
    "条件概率",
    "边际成本",
    "熵",
    "特征向量",
    "机会成本",
    "角动量守恒",
    "大数定律",
    "纳什均衡",
    "量子隧穿",
    "置信区间",
)
COMPLETION_BUDGET = 1536
CHAT_PATH = "/v1/chat/completions"
MODEL_PATH = "/v1/models"

JsonObject = dict[str, object]


class SmokeError(RuntimeError):
    pass


def chat_url(value: str) -> "SplitResult":
    try:
        url = urlsplit(value)
        _ = url.port
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
    ):
        raise argparse.ArgumentTypeError("请提供不含账号、查询参数或片段的 HTTP(S) URL")
    path = url.path.rstrip("/")
    if not path.endswith(CHAT_PATH):
        path += CHAT_PATH
    return url._replace(path=path)


def positive_seconds(value: str) -> int:
    seconds = int(value)
    if seconds < 1:
        raise argparse.ArgumentTypeError("超时时间必须为正整数秒")
    return seconds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="向运行中的服务器发送固定的十轮中文问答并完整回传已有助手消息。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "python3 tools/chat_prefix_smoke.py --url http://127.0.0.1:17384 "
            "--output-dir artifacts/chat-prefix-tp1\n\n"
            f"每轮上限为 {COMPLETION_BUDGET} 个生成词元。采样使用服务器设置。\n"
            "输出包括 report.txt、turns.json、aggregate.json 和原始请求响应。\n"
            "发生 HTTP、响应格式或用量异常时退出码为 1。答案质量提示供人工复核。"
        ),
    )
    parser.add_argument("--url", required=True, type=chat_url, help="服务器根地址或完整聊天 URL")
    parser.add_argument("--output-dir", required=True, type=Path, help="新建或空的证据目录")
    parser.add_argument("--model", help="模型 ID。省略时使用 /v1/models 返回的唯一模型")
    parser.add_argument(
        "--timeout", type=positive_seconds, default=180, help="请求超时秒数。默认 180"
    )
    return parser.parse_args()


def exchange(
    url: "SplitResult", timeout: int, evidence: Path, body: bytes | None = None
) -> tuple[int, bytes]:
    connection = (
        http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    )
    with closing(connection(url.netloc, timeout=timeout)) as client:
        if body is None:
            client.request("GET", url.path)
        else:
            client.request("POST", url.path, body, {"Content-Type": "application/json"})
        with client.getresponse() as response:
            status = response.status
            raw = response.read()
    evidence.write_bytes(raw)
    return status, raw


def response_object(status: int, raw: bytes) -> JsonObject:
    if status != HTTPStatus.OK:
        raise SmokeError(f"服务器返回 HTTP {status}。原始响应已保存。")
    try:
        value = json.loads(raw)
    except ValueError as error:
        raise SmokeError("响应不是有效的 JSON。") from error
    if not isinstance(value, dict):
        raise SmokeError("响应 JSON 应为对象。")
    if value.get("error") is not None:
        raise SmokeError(f"API 返回错误 {value['error']!r}")
    return value


def discover_model(url: "SplitResult", timeout: int, output: Path) -> str:
    models_url = url._replace(path=url.path.removesuffix(CHAT_PATH) + MODEL_PATH)
    status, raw = exchange(models_url, timeout, output / "models.response.json")
    data = response_object(status, raw).get("data")
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        model = data[0].get("id")
        if isinstance(model, str) and model:
            return model
    raise SmokeError("模型列表应包含唯一模型 ID。可通过 --model 指定模型。")


def read_completion(payload: JsonObject) -> tuple[JsonObject, str]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise SmokeError("预期单一聊天选项。")
    choice = choices[0]
    finish = choice.get("finish_reason")
    if finish not in ("stop", "length"):
        raise SmokeError(f"意外的结束原因为 {finish!r}。")
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise SmokeError("缺少有效的助手机器人消息。")
    for field in ("content", "reasoning_content"):
        value = message.get(field)
        if value is not None and not isinstance(value, str):
            raise SmokeError(f"助手消息的 {field} 应为字符串或 null。")
    return message, finish


def token_count(source: JsonObject, key: str) -> int:
    value = source.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SmokeError(f"用量中的 {key} 应为非负整数。")
    return value


def read_usage(payload: JsonObject) -> tuple[JsonObject, dict[str, int]]:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        raise SmokeError("响应缺少用量对象 usage。")
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        raise SmokeError("响应缺少提示词用量详情 prompt_tokens_details。")
    prompt = token_count(usage, "prompt_tokens")
    completion = token_count(usage, "completion_tokens")
    total = token_count(usage, "total_tokens")
    cached = token_count(details, "cached_tokens")
    if cached > prompt or completion > COMPLETION_BUDGET or prompt + completion != total:
        raise SmokeError("缓存、生成或总词元数与实际用量约束不符。")
    return usage, {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_prompt_tokens": cached,
        "total_tokens": total,
    }


def visible_answer(message: JsonObject, finish: str) -> tuple[str, list[str]]:
    answer = str(message.get("content") or "")
    if message.get("reasoning_content") is None:
        _, separator, tail = answer.partition("</think>")
        if separator:
            answer = tail
        elif answer.lstrip().startswith("<think>"):
            answer = ""
    notes = []
    if finish == "length":
        notes.append("达到生成词元上限。答案可能被截断。")
    if not answer.strip():
        notes.append("没有可见答案。")
    elif not re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", answer):
        notes.append("可见答案中没有检测到常用汉字。")
    if "<think>" in answer or "</think>" in answer or "\ufffd" in answer:
        notes.append("可见答案含有推理标记或替换字符。")
    return answer, notes


def json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"


def token_line(counts: "Mapping[str, int]") -> str:
    return (
        f"提示词元 {counts['prompt_tokens']} (缓存 {counts['cached_prompt_tokens']})"
        f" | 生成词元 {counts['completion_tokens']} | 总计 {counts['total_tokens']}"
    )


def run_turn(
    args: argparse.Namespace, model: str, history: list[JsonObject], record: JsonObject
) -> tuple[str, dict[str, int], list[str]]:
    stem = f"turn-{record['turn']:02}"
    body = json_bytes(
        {"model": model, "messages": history, "max_completion_tokens": COMPLETION_BUDGET}
    )
    (args.output_dir / f"{stem}.request.json").write_bytes(body)
    status, raw = exchange(args.url, args.timeout, args.output_dir / f"{stem}.response.json", body)
    record["http_status"] = status
    payload = response_object(status, raw)
    message, finish = read_completion(payload)
    usage, counts = read_usage(payload)
    answer, notes = visible_answer(message, finish)
    record.update(finish_reason=finish, usage=usage, quality_notes=notes)
    history.append(message)
    return answer, counts, notes


def run(args: argparse.Namespace) -> int:
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SmokeError(f"证据目录 {output} 中已有文件。请指定新目录。")
    history: list[JsonObject] = [{"role": "system", "content": SYSTEM_PROMPT}]
    turns: list[JsonObject] = []
    totals: Counter[str] = Counter(
        prompt_tokens=0, cached_prompt_tokens=0, completion_tokens=0, total_tokens=0
    )
    completed = 0
    failure = None
    with (output / "report.txt").open("x", encoding="utf-8") as report:
        report.write(f"十轮中文对话缓存检查\n\n系统提示\n{SYSTEM_PROMPT}\n")
        report.write("请人工复核答案的事实准确性、是否切题及有无重复。\n")
        report.write("缓存词元数取自 API 用量。不同运行使用各自的实际生成结果。\n")
        try:
            model = args.model or discover_model(args.url, args.timeout, output)
            report.write(f"模型 {model} | 每轮生成上限 {COMPLETION_BUDGET} 词元\n")
            for turn, topic in enumerate(TOPICS, 1):
                question = f"向普通人解释什么是{topic}。"
                history.append({"role": "user", "content": question})
                record: JsonObject = {
                    "turn": turn,
                    "topic": topic,
                    "messages_in_request": len(history),
                }
                turns.append(record)
                report.write(f"\n第 {turn:02} 轮\n用户\n{question}\n")
                try:
                    answer, counts, notes = run_turn(args, model, history, record)
                except (SmokeError, OSError, http.client.HTTPException) as error:
                    record["error"] = str(error)
                    raise
                totals.update(counts)
                completed += 1
                line = f"HTTP {record['http_status']} | 结束原因 {record['finish_reason']} | "
                report.write(f"助手的可见答案\n{answer.strip() or '[无可见答案]'}\n")
                report.write(f"{line}{token_line(counts)}\n")
                for note in notes:
                    report.write(f"质量提示　{note}\n")
                sys.stdout.write(f"第 {turn:02} 轮 {topic}　{line}{token_line(counts)}\n")
                sys.stdout.flush()
                report.flush()
                (output / "turns.json").write_bytes(json_bytes(turns))
        except (SmokeError, OSError, http.client.HTTPException) as error:
            failure = str(error)
            report.write(f"\n运行中止　{failure}\n")
            sys.stderr.write(f"运行中止　{failure}\n")
        report.write(f"\n已完成 {completed}/{len(TOPICS)} 轮\n{token_line(totals)}\n")
    (output / "turns.json").write_bytes(json_bytes(turns))
    (output / "aggregate.json").write_bytes(
        json_bytes({"turns_completed": completed, "turns_attempted": len(turns), **totals})
    )
    return int(failure is not None)


def main() -> int:
    args = parse_args()
    try:
        return run(args)
    except (SmokeError, OSError) as error:
        sys.stderr.write(f"运行失败　{error}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
