"""Independent Evaluation Agent (Phase 2 & Phase 7)."""

from __future__ import annotations

import json
from typing import Any

from code.tools.validation import validate_client_constraints


class EvaluationAgent:
    """Independently inspects a generated decision for evidence support, constraint compliance, and quality."""

    def evaluate_case(
        self,
        plan: dict[str, Any],
        evidence: dict[str, Any],
        brief_ctx: dict[str, Any],
        perf_ctx: dict[str, Any],
    ) -> dict[str, Any]:
        request = evidence["request"]
        as_of = request["as_of"]
        checks: dict[str, bool] = {}
        reasons: list[str] = []

        val_ctx = {
            "request": request,
            "scopes": evidence["scopes"],
            "placements": perf_ctx["placements"],
            "mutually_exclusive_blocks": plan.get("mutually_exclusive_blocks", False),
        }
        constraint_res = validate_client_constraints(plan, val_ctx)
        checks["budget_and_constraints"] = constraint_res["valid"]
        if not constraint_res["valid"]:
            reasons.extend(constraint_res["errors"])

        valid_source_ids = self._collect_valid_source_ids(evidence, perf_ctx)
        fabricated_refs = [
            ref["source_id"]
            for ref in plan.get("evidence_refs", [])
            if ref.get("source_id") not in valid_source_ids
        ]
        checks["no_fabricated_evidence"] = len(fabricated_refs) == 0 and len(plan.get("evidence_refs", [])) > 0
        if fabricated_refs:
            reasons.append(f"Fabricated/unknown source_ids cited: {fabricated_refs}")
        if not plan.get("evidence_refs"):
            reasons.append("No evidence_refs cited.")

        future_ids = self._collect_future_source_ids(evidence, as_of)
        leaked_ids = [
            ref["source_id"]
            for ref in plan.get("evidence_refs", [])
            if ref.get("source_id") in future_ids
        ]
        checks["as_of_cutoff_respected"] = len(leaked_ids) == 0
        if leaked_ids:
            reasons.append(f"Future source_ids leaked past as_of={as_of}: {leaked_ids}")

        checks["objective_aligned"] = True
        dm_map = {(d["ad_variant_id"], d["scope"]["scope_id"]): d for d in plan.get("decision_metrics", [])}
        for alloc in plan.get("allocations", []):
            key = (alloc["ad_variant_id"], alloc["scope"]["scope_id"])
            dm = dm_map.get(key)
            if not dm:
                checks["objective_aligned"] = False
                reasons.append(f"Funded placement {key} missing from decision_metrics_json")
            else:
                if dm["primary"]["name"] != request["objective"]:
                    checks["objective_aligned"] = False
                    reasons.append(f"Primary metric {dm['primary']['name']} != request objective {request['objective']}")
                if dm["secondary"]["meets_limit"] is not True:
                    checks["objective_aligned"] = False
                    reasons.append(f"Funded placement {key} secondary meets_limit != True")

        try:
            for k in ("allocations", "decision_metrics", "creative_recommendations", "comparisons", "evidence_refs"):
                json.dumps(plan[k], ensure_ascii=False)
            checks["schema_valid"] = bool((plan.get("rationale") or "").strip())
            if not checks["schema_valid"]:
                reasons.append("Rationale is empty.")
        except Exception as exc:
            checks["schema_valid"] = False
            reasons.append(f"JSON serialization error: {exc}")

        passed = all(checks.values())
        score = round(100.0 * sum(1 for v in checks.values() if v) / len(checks), 1)
        return {
            "case_id": request["case_id"],
            "verdict": "PASS" if passed else "FAIL",
            "score": score,
            "checks": checks,
            "reasons": reasons,
        }

    @staticmethod
    def _collect_valid_source_ids(evidence: dict[str, Any], perf_ctx: dict[str, Any]) -> set[str]:
        valid: set[str] = {evidence["request"]["case_id"]}
        for sc in evidence["scopes"]:
            valid.add(sc["scope_id"])
        for d in evidence["deliveries"]:
            valid.add(d["delivery_id"])
            valid.add(d["ad_id"])
        for ex in perf_ctx.get("explicit_deliveries", []):
            valid.add(ex["delivery_id"])
            valid.add(ex["ad_id"])
            valid.add(ex["scope_id"])
        for ab in evidence.get("ab_tests", []):
            valid.add(ab["comparison_id"])
        for vsegs in evidence.get("video_segments", {}).values():
            for v in vsegs:
                valid.add(v["segment_report_id"])
        for lim_info in evidence.get("limits_map", {}).values():
            for l in lim_info.get("all_visible", []):
                valid.add(l["limit_id"])
        for p in perf_ctx["placements"]:
            for op in p["metrics"]["outcome_parts"]:
                if op.get("report_id"):
                    valid.add(op["report_id"])
                if op.get("funnel_report_id"):
                    valid.add(op["funnel_report_id"])
            for sp in p["metrics"]["secondary_parts"]:
                if sp.get("report_id"):
                    valid.add(sp["report_id"])
        for pa in evidence.get("peer_ads", []):
            valid.add(pa["creative"]["ad_id"])
        return valid

    @staticmethod
    def _collect_future_source_ids(evidence: dict[str, Any], as_of: str) -> set[str]:
        future: set[str] = set()
        for d in evidence["deliveries"]:
            did = d["delivery_id"]
            for o in evidence["outcomes_by_delivery"].get(did, []):
                if (o.get("reported_on") or "") > as_of:
                    future.add(o["report_id"])
            for s in evidence["secondaries_by_delivery"].get(did, []):
                if (s.get("reported_on") or "") > as_of:
                    future.add(s["report_id"])
        return future
