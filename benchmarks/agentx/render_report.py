from __future__ import annotations

import argparse
from pathlib import Path

from report_data import load_run_payload, parse_run_spec
from report_template import render_html

DEFAULT_TITLE = "B200 · DeepSeek-V4.1-Flash · FP4 · sglang.cpp"


def build_report(
    run_specs: list[str],
    output: Path,
    *,
    title: str = DEFAULT_TITLE,
    date_str: str | None = None,
) -> Path:
    runs = []
    inferred_dates: list[str] = []
    for idx, raw_spec in enumerate(run_specs):
        spec = parse_run_spec(raw_spec, idx)
        payload, run_date = load_run_payload(spec)
        runs.append(payload)
        if run_date:
            inferred_dates.append(run_date)
    resolved_date = date_str or (max(inferred_dates) if inferred_dates else "unknown")
    document = {
        "title": title,
        "date": resolved_date,
        "runs": runs,
    }
    html_text = render_html(document)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html_text, encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a deterministic single-file dark-mode InferenceX 10-chart HTML report"
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help=(
            'Run spec: label="TP2 · c=8" topology=tp2 concurrency=8 dir=... score=... '
            "(supports tp2/tep2/tp4/tep4/dep4/dep8; chips defaults to tp*dp)"
        ),
    )
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output HTML path")
    parser.add_argument("--title", default=DEFAULT_TITLE, help="Report page title")
    parser.add_argument("--date", default=None, help="Explicit report date (YYYY-MM-DD)")
    args = parser.parse_args()
    out = build_report(args.run, args.output, title=args.title, date_str=args.date)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
