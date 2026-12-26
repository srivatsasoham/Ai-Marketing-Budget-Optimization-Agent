"""Deterministic budget, constraint, and output.csv schema validation tools."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from code.config.settings import OUTPUT_COLUMNS


def validate_budget_allocation(plan: dict[str, Any], budget: float) -> dict[str, Any]:
    """Verify that allocations are non-negative and reconcile exactly with total budget."""
    errors: list[str] = []
    allocations = plan.get("allocations", [])
    if not isinstance(allocations, list):
        return {"valid": False, "errors": ["allocations must be a list"], "allocated_usd": 0.0, "unallocated_usd": budget}

    total_alloc = 0.0
    for idx, item in enumerate(allocations):
        if not isinstance(item, dict):
            errors.append(f"allocation[{idx}] is not an object")
            continue
        amt = item.get("allocation_usd")
        if amt is None or not isinstance(amt, (int, float)) or amt < 0:
            errors.append(f"allocation[{idx}] has invalid allocation_usd: {amt}")
            continue
        if amt == 0:
            errors.append(f"allocation[{idx}] has zero allocation_usd (omit unfunded placements)")
        total_alloc += float(amt)
        if not item.get("ad_variant_id"):
            errors.append(f"allocation[{idx}] missing ad_variant_id")
        scope = item.get("scope") or {}
        if not isinstance(scope, dict) or not scope.get("scope_id"):
            errors.append(f"allocation[{idx}] missing scope.scope_id")

    unalloc = plan.get("unallocated_budget_usd")
    if unalloc is None or not isinstance(unalloc, (int, float)) or unalloc < -1e-6:
        errors.append(f"invalid unallocated_budget_usd: {unalloc}")
    else:
        if abs((total_alloc + float(unalloc)) - float(budget)) > 1e-4:
            errors.append(
                f"budget mismatch: allocated ({total_alloc}) + unallocated ({unalloc}) != budget ({budget})"
            )
    if total_alloc > float(budget) + 1e-4:
        errors.append(f"total allocated ({total_alloc}) exceeds budget ({budget})")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "allocated_usd": round(total_alloc, 4),
        "unallocated_usd": round(float(unalloc or 0.0), 4),
    }


def validate_client_constraints(plan: dict[str, Any], client_context: dict[str, Any]) -> dict[str, Any]:
    """Validate eligibility, scope caps, ad limits, secondary metric limits, and creative clearances."""
    errors: list[str] = []
    warnings: list[str] = []

    budget = float(client_context["request"]["budget_usd"])
    budget_res = validate_budget_allocation(plan, budget)
    errors.extend(budget_res["errors"])

    scopes_by_id = {s["scope_id"]: s for s in client_context.get("scopes", [])}
    placements = {(p["ad_id"], p["scope_id"]): p for p in client_context.get("placements", [])}

    scope_spend: dict[str, float] = {}
    seen_pairs: set[tuple[str, str]] = set()

    for alloc in plan.get("allocations", []):
        ad_id = alloc.get("ad_variant_id")
        scope_id = (alloc.get("scope") or {}).get("scope_id")
        amt = float(alloc.get("allocation_usd") or 0.0)
        pair = (ad_id, scope_id)

        if pair in seen_pairs:
            errors.append(f"duplicate allocation for ({ad_id}, {scope_id})")
        seen_pairs.add(pair)

        scope = scopes_by_id.get(scope_id)
        if not scope:
            errors.append(f"scope {scope_id} does not belong to case {client_context['request']['case_id']}")
            continue

        if scope.get("eligible") != 1:
            errors.append(f"scope {scope_id} is not eligible (eligible={scope.get('eligible')})")

        scope_cap = scope.get("max_spend_usd")
        if scope_cap is not None and amt > float(scope_cap) + 1e-6:
            errors.append(f"allocation ${amt} for ({ad_id}, {scope_id}) exceeds scope cap ${scope_cap}")

        scope_spend[scope_id] = scope_spend.get(scope_id, 0.0) + amt

        p = placements.get(pair)
        if not p:
            errors.append(f"no performance evidence found for ({ad_id}, {scope_id})")
            continue

        if p.get("ad_source") == "peer":
            errors.append(f"cannot allocate client budget to peer ad {ad_id}")

        ad_cap = p.get("effective_ad_max_spend_usd")
        if ad_cap is not None and amt > float(ad_cap) + 1e-6:
            errors.append(f"allocation ${amt} for ({ad_id}, {scope_id}) exceeds ad limit cap ${ad_cap}")

        if p.get("remaining_capacity") == 0:
            errors.append(f"({ad_id}, {scope_id}) has remaining_capacity == 0")

        if not p.get("creative_cleared", True):
            errors.append(f"({ad_id}, {scope_id}) fails creative/placement clearance: {p.get('creative_clearance_reason')}")

        sec = p["metrics"]["secondary"]
        if sec.get("status") != "confirmed":
            errors.append(f"({ad_id}, {scope_id}) funded despite non-confirmed secondary status: {sec.get('status')}")
        elif sec.get("meets_limit") is not True:
            errors.append(
                f"({ad_id}, {scope_id}) violates secondary limit ({sec.get('value')}% vs {sec.get('operator')} {sec.get('limit')}%)"
            )

        prim = p["metrics"]["primary"]
        if prim.get("status") not in ("confirmed", "projected"):
            errors.append(f"({ad_id}, {scope_id}) funded despite primary status={prim.get('status')}")

    for scope_id, spent in scope_spend.items():
        scope = scopes_by_id.get(scope_id)
        if scope and scope.get("max_spend_usd") is not None:
            cap = float(scope["max_spend_usd"])
            if spent > cap + 1e-6:
                errors.append(f"total scope spend ${spent} in {scope_id} exceeds scope cap ${cap}")

    if client_context.get("mutually_exclusive_blocks") and len(plan.get("allocations", [])) > 1:
        errors.append("mutually exclusive block request allocated more than one placement")

    dm_list = plan.get("decision_metrics", [])
    if not isinstance(dm_list, list):
        errors.append("decision_metrics must be a list")

    for idx, cmp_obj in enumerate(plan.get("comparisons", [])):
        if not isinstance(cmp_obj, dict):
            errors.append(f"comparisons[{idx}] is not an object")
            continue
        for req_k in ("status", "arms", "varied", "held_fixed"):
            if req_k not in cmp_obj:
                errors.append(f"comparisons[{idx}] missing '{req_k}'")
            elif req_k in ("arms", "varied", "held_fixed") and not isinstance(cmp_obj[req_k], list):
                errors.append(f"comparisons[{idx}].{req_k} must be a list of strings")

    return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings}


def validate_output_csv(csv_path: str | Path, requests_csv_path: str | Path) -> dict[str, Any]:
    """Validate exact schema, row count, case_id coverage, and JSON cell formatting of output.csv."""
    csv_path = Path(csv_path)
    requests_csv_path = Path(requests_csv_path)
    errors: list[str] = []

    if not csv_path.exists():
        return {"valid": False, "errors": [f"Output file does not exist: {csv_path}"], "row_count": 0}

    raw_bytes = csv_path.read_bytes()
    if b"\r\n" in raw_bytes:
        errors.append("CSV uses CRLF line endings; expected LF line endings")

    with requests_csv_path.open("r", encoding="utf-8", newline="") as f:
        req_rows = list(csv.DictReader(f))
    expected_ids = [r["case_id"] for r in req_rows]
    req_by_id = {r["case_id"]: r for r in req_rows}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows:
        return {"valid": False, "errors": ["Output CSV is empty"], "row_count": 0}

    header = rows[0]
    if header != OUTPUT_COLUMNS:
        errors.append(f"Header mismatch: got {header}, expected {OUTPUT_COLUMNS}")

    data_rows = rows[1:]
    if len(data_rows) != len(expected_ids):
        errors.append(f"Row count mismatch: got {len(data_rows)}, expected {len(expected_ids)}")

    seen_ids: list[str] = []
    json_cols = [
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ]
    for r_idx, raw in enumerate(data_rows, start=1):
        if len(raw) != len(OUTPUT_COLUMNS):
            errors.append(f"Row {r_idx}: column count {len(raw)} != {len(OUTPUT_COLUMNS)}")
            continue
        rec = dict(zip(OUTPUT_COLUMNS, raw))
        cid = rec["case_id"]
        seen_ids.append(cid)
        if cid not in req_by_id:
            errors.append(f"Row {r_idx}: unknown case_id {cid}")
            continue

        for jc in json_cols:
            cell = rec[jc]
            if "\n" in cell or "\r" in cell:
                errors.append(f"{cid}.{jc}: JSON cell contains newline")
            try:
                parsed = json.loads(cell)
                if not isinstance(parsed, list):
                    errors.append(f"{cid}.{jc}: JSON cell is not a list")
            except json.JSONDecodeError as exc:
                errors.append(f"{cid}.{jc}: invalid JSON ({exc})")

        try:
            unalloc = float(rec["unallocated_budget_usd"])
            allocs = json.loads(rec["allocations_json"])
            budget = float(req_by_id[cid]["budget_usd"])
            alloc_sum = sum(float(a["allocation_usd"]) for a in allocs)
            if abs((alloc_sum + unalloc) - budget) > 1e-4:
                errors.append(f"{cid}: budget mismatch ({alloc_sum} + {unalloc} != {budget})")
        except Exception as exc:
            errors.append(f"{cid}: budget reconciliation error ({exc})")

        if not (rec["rationale"] or "").strip():
            errors.append(f"{cid}: rationale is empty")

    if seen_ids != expected_ids:
        missing = set(expected_ids) - set(seen_ids)
        extra = set(seen_ids) - set(expected_ids)
        if missing or extra:
            errors.append(f"case_id coverage mismatch: missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "row_count": len(data_rows),
    }
