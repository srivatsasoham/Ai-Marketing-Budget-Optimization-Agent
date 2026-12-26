"""Main entry point for the AI Marketing Budget Optimization Agent."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code.agents.orchestrator import MarketingOrchestrator
from code.config.settings import (
    DATASET_DIR,
    EVALUATION_DIR,
    OUTPUT_COLUMNS,
    RuntimeConfig,
)
from code.tools.data_retrieval import get_datastore
from code.tools.validation import validate_output_csv

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("marketing_agent")


def write_usage_report(usage_summary: dict[str, Any], config: RuntimeConfig, out_path: Path) -> None:
    """Write token usage and cost analysis to evaluation/usage_report.md."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Execution Mode**: `{config.llm_provider}` (LLM=`{config.llm_model}`, VLM=`{config.vlm_model}`, live_api_calls=`{config.use_llm}`)",
        f"- **Scored Requests Processed**: {usage_summary['num_requests']}",
        f"- **Total Model API Calls**: {usage_summary['total_calls']}",
        f"- **Total Input Tokens**: {usage_summary['total_input_tokens']}",
        f"- **Total Output Tokens**: {usage_summary['total_output_tokens']}",
        f"- **Total Tokens**: {usage_summary['total_tokens']}",
        f"- **Average Tokens per Request**: {usage_summary['avg_tokens_per_request']}",
        f"- **Estimated Total Cost (USD)**: ${usage_summary['estimated_total_cost_usd']:.6f}",
        f"- **Estimated Cost per Request (USD)**: ${usage_summary['estimated_cost_per_request_usd']:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if usage_summary["models"]:
        for m in usage_summary["models"]:
            lines.append(
                f"| {m['provider']} | {m['model']} | {m['calls']} | {m['input_tokens']} | "
                f"{m['output_tokens']} | {m['total_tokens']} | ${m['estimated_cost_usd']:.6f} |"
            )
    else:
        lines.append(
            f"| {config.llm_provider} | {config.llm_model} | 0 | 0 | 0 | 0 | $0.000000 |"
        )
    lines.extend([
        "",
        "## Notes",
        "- When no external LLM/VLM API key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`) is configured, "
        "the pipeline executes using the deterministic optimization, retrieval, and cached multimodal visual-inspection engine "
        "with 0 external model API tokens.",
        "- Creative visual observations are cached per unique media asset in `code/cache/media_vision_cache.json` to avoid repeated VLM calls.",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def run_pipeline(
    requests_path: Path,
    output_csv_path: Path,
    traces_path: Path,
    usage_report_path: Path,
    config: RuntimeConfig,
    case_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Run all marketing requests through the agent orchestrator and write CSV, traces, and usage report."""
    get_datastore()
    with requests_path.open("r", encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))

    if case_filter:
        requests = [r for r in requests if r["case_id"] in case_filter]

    orchestrator = MarketingOrchestrator(config=config)
    csv_rows: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []

    for req in requests:
        res = orchestrator.process_request(req)
        csv_rows.append(orchestrator.to_csv_row(res["plan"]))
        traces.append({
            **res["trace"],
            "plan": res["plan"],
            "verdict": res["verdict"],
        })

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with output_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)

    traces_path.parent.mkdir(parents=True, exist_ok=True)
    with traces_path.open("w", encoding="utf-8", newline="") as f:
        for tr in traces:
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")

    usage_summary = orchestrator.ledger.summary(len(requests))
    write_usage_report(usage_summary, config, usage_report_path)

    schema_check = validate_output_csv(output_csv_path, requests_path) if not case_filter else {"valid": True, "errors": [], "row_count": len(csv_rows)}
    pass_count = sum(1 for t in traces if t["evaluator_verdict"] == "PASS")
    logger.info(
        "Processed %d requests -> %s (in-pipeline PASS=%d/%d, schema_valid=%s)",
        len(requests),
        output_csv_path,
        pass_count,
        len(requests),
        schema_check["valid"],
    )
    return {
        "processed": len(requests),
        "pass_count": pass_count,
        "schema_check": schema_check,
        "usage_summary": usage_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI Marketing Budget Optimization Agent.")
    parser.add_argument("--sample", action="store_true", help="Run on dataset/sample_marketing_requests.csv instead of scored requests.")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path (default: repo output.csv).")
    parser.add_argument("--no-llm", action="store_true", help="Force deterministic/cached-multimodal mode without calling external LLM APIs.")
    parser.add_argument("--case-id", type=str, default=None, help="Optional comma-separated case_ids to run.")
    args = parser.parse_args()

    requests_path = DATASET_DIR / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    output_path = args.output or (REPO_ROOT / ("sample_run_output.csv" if args.sample else "output.csv"))
    traces_path = EVALUATION_DIR / "traces" / ("sample_traces.jsonl" if args.sample else "scored_traces.jsonl")
    usage_path = EVALUATION_DIR / ("sample_usage_report.md" if args.sample else "usage_report.md")

    case_filter = {c.strip() for c in args.case_id.split(",") if c.strip()} if args.case_id else None
    config = RuntimeConfig.from_env(force_no_llm=args.no_llm)

    res = run_pipeline(
        requests_path=requests_path,
        output_csv_path=output_path,
        traces_path=traces_path,
        usage_report_path=usage_path,
        config=config,
        case_filter=case_filter,
    )
    if not res["schema_check"]["valid"]:
        logger.error("Schema validation failed: %s", res["schema_check"]["errors"])
        sys.exit(1)


if __name__ == "__main__":
    main()
