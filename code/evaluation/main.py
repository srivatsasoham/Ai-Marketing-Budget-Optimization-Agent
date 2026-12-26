"""Independent evaluation pipeline for scored marketing requests and sample benchmark (Phase 7)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code.agents.brief_agent import BriefAgent
from code.agents.creative_agent import CreativeAgent
from code.agents.evaluation_agent import EvaluationAgent
from code.agents.performance_agent import PerformanceAgent
from code.config.settings import (
    DATASET_DIR,
    EVALUATION_DIR,
    EVALUATION_MD_PATH,
    OUTPUT_CSV_PATH,
    RuntimeConfig,
)
from code.tools.data_retrieval import retrieve_relevant_evidence
from code.tools.validation import validate_output_csv


def evaluate_csv(
    requests_path: Path,
    output_csv_path: Path,
    eval_md_path: Path,
    eval_json_path: Path,
    reference_csv_path: Path | None = None,
) -> dict[str, Any]:
    """Independently evaluate every row in output_csv_path against DB evidence and client constraints."""
    schema_res = validate_output_csv(output_csv_path, requests_path)

    with requests_path.open("r", encoding="utf-8", newline="") as f:
        requests = {r["case_id"]: r for r in csv.DictReader(f)}

    with output_csv_path.open("r", encoding="utf-8", newline="") as f:
        outputs = list(csv.DictReader(f))

    ref_by_id: dict[str, dict[str, Any]] = {}
    if reference_csv_path and reference_csv_path.exists():
        with reference_csv_path.open("r", encoding="utf-8", newline="") as f:
            ref_by_id = {r["case_id"]: r for r in csv.DictReader(f)}

    config = RuntimeConfig.from_env(force_no_llm=True)
    brief_agent = BriefAgent()
    perf_agent = PerformanceAgent()
    creative_agent = CreativeAgent(config)
    eval_agent = EvaluationAgent()

    verdicts: list[dict[str, Any]] = []
    budget_violations = 0
    secondary_violations = 0
    fabricated_claim_cases = 0
    cutoff_violations = 0
    ref_exact_alloc_matches = 0

    for row in outputs:
        cid = row["case_id"]
        req = requests[cid]
        evidence = retrieve_relevant_evidence(req)
        brief_ctx = brief_agent.run(req, evidence["scopes"])
        perf_ctx = perf_agent.run(evidence)
        creative_agent.run(evidence, brief_ctx, perf_ctx["placements"])

        plan = {
            "case_id": cid,
            "allocations": json.loads(row["allocations_json"]),
            "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
            "decision_metrics": json.loads(row["decision_metrics_json"]),
            "creative_recommendations": json.loads(row["creative_recommendations_json"]),
            "comparisons": json.loads(row["comparisons_json"]),
            "evidence_refs": json.loads(row["evidence_refs_json"]),
            "rationale": row["rationale"],
            "mutually_exclusive_blocks": (
                "book at most one complete block" in (req["question"] or "").lower()
                or "full-budget alternatives" in (req["question"] or "").lower()
            ),
        }

        v = eval_agent.evaluate_case(plan=plan, evidence=evidence, brief_ctx=brief_ctx, perf_ctx=perf_ctx)
        if not v["checks"].get("budget_and_constraints", True):
            for r in v["reasons"]:
                if "budget" in r.lower() or "cap" in r.lower() or "exceeds" in r.lower():
                    budget_violations += 1
                    break
            for r in v["reasons"]:
                if "secondary" in r.lower():
                    secondary_violations += 1
                    break
        if not v["checks"].get("no_fabricated_evidence", True):
            fabricated_claim_cases += 1
        if not v["checks"].get("as_of_cutoff_respected", True):
            cutoff_violations += 1

        if cid in ref_by_id:
            ref_allocs = json.loads(ref_by_id[cid]["allocations_json"])
            ref_unalloc = float(ref_by_id[cid]["unallocated_budget_usd"])
            got_set = {(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in plan["allocations"]}
            ref_set = {(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in ref_allocs}
            ref_match = (got_set == ref_set) and abs(plan["unallocated_budget_usd"] - ref_unalloc) < 1e-4
            if ref_match:
                ref_exact_alloc_matches += 1
            v["reference_allocation_match"] = ref_match

        verdicts.append(v)

    total = len(verdicts)
    passed = sum(1 for v in verdicts if v["verdict"] == "PASS")
    failed = total - passed
    avg_score = round(sum(v["score"] for v in verdicts) / max(1, total), 2)

    report = {
        "total_requests_processed": total,
        "successful_requests": passed,
        "failed_requests": failed,
        "budget_violations": budget_violations,
        "protected_metric_violations": secondary_violations,
        "unsupported_or_fabricated_claim_cases": fabricated_claim_cases,
        "cutoff_violations": cutoff_violations,
        "output_schema_valid": schema_res["valid"],
        "output_schema_errors": schema_res["errors"],
        "overall_evaluation_score": avg_score,
        "reference_cases_compared": len(ref_by_id),
        "reference_exact_allocation_matches": ref_exact_alloc_matches if ref_by_id else None,
        "verdicts": verdicts,
    }

    eval_json_path.parent.mkdir(parents=True, exist_ok=True)
    eval_json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    md_lines = [
        "# Independent Evaluation Report",
        "",
        "## Summary",
        "",
        f"- **Total Requests Processed**: {total}",
        f"- **Successful Requests (PASS)**: {passed}",
        f"- **Failed Requests (FAIL)**: {failed}",
        f"- **Budget & Cap Violations**: {budget_violations}",
        f"- **Protected Secondary Metric Violations**: {secondary_violations}",
        f"- **Unsupported / Fabricated Evidence Cases**: {fabricated_claim_cases}",
        f"- **Temporal Cutoff (`as_of`) Violations**: {cutoff_violations}",
        f"- **Output Schema Validation**: `{schema_res['valid']}`",
        f"- **Overall Evaluation Score**: {avg_score}%",
    ]
    if ref_by_id:
        md_lines.append(
            f"- **Sample Reference Allocation Exact Match**: {ref_exact_alloc_matches}/{len(ref_by_id)}"
        )

    md_lines.extend([
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | Verdict | Score | Budget & Constraints | Evidence Valid | Cutoff Respected | Objective Aligned | Schema Valid | Notes |",
        "| --- | --- | ---: | --- | --- | --- | --- | --- | --- |",
    ])
    for v in verdicts:
        c = v["checks"]
        note = "; ".join(v["reasons"]) if v["reasons"] else "All retrieval, constraint, cutoff, and output checks passed."
        md_lines.append(
            f"| {v['case_id']} | {v['verdict']} | {v['score']} | {c['budget_and_constraints']} | "
            f"{c['no_fabricated_evidence']} | {c['as_of_cutoff_respected']} | {c['objective_aligned']} | "
            f"{c['schema_valid']} | {note} |"
        )
    md_lines.append("")
    eval_md_path.write_text("\n".join(md_lines), encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run independent evaluator on generated output CSV.")
    parser.add_argument("--sample", action="store_true", help="Evaluate sample_run_output.csv against sample_marketing_requests.csv and sample_output.csv.")
    parser.add_argument("--csv", type=Path, default=None, help="Path to output CSV to evaluate.")
    args = parser.parse_args()

    if args.sample:
        req_path = DATASET_DIR / "sample_marketing_requests.csv"
        csv_path = args.csv or (REPO_ROOT / "sample_run_output.csv")
        ref_path = DATASET_DIR / "sample_output.csv"
        md_path = EVALUATION_DIR / "sample_evaluation.md"
        json_path = EVALUATION_DIR / "sample_evaluation_report.json"
    else:
        req_path = DATASET_DIR / "marketing_requests.csv"
        csv_path = args.csv or OUTPUT_CSV_PATH
        ref_path = None
        md_path = EVALUATION_MD_PATH
        json_path = EVALUATION_DIR / "evaluation_report.json"

    report = evaluate_csv(req_path, csv_path, md_path, json_path, reference_csv_path=ref_path)
    print(
        f"Evaluated {report['total_requests_processed']} cases: "
        f"PASS={report['successful_requests']}, FAIL={report['failed_requests']}, "
        f"Score={report['overall_evaluation_score']}%, SchemaValid={report['output_schema_valid']}"
    )
    if report["reference_cases_compared"]:
        print(
            f"Sample exact allocation matches: {report['reference_exact_allocation_matches']}/{report['reference_cases_compared']}"
        )
    if report["failed_requests"] > 0 or not report["output_schema_valid"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
