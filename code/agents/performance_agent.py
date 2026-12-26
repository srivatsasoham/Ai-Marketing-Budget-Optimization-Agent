"""Performance Analysis Agent (Phase 2)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from code.optimization.budget_optimizer import extract_unit_values
from code.tools.metrics import compute_placement_metrics


class PerformanceAgent:
    """Aggregates delivery, outcome, secondary, and limit evidence strictly at as_of."""

    def run(self, evidence: dict[str, Any]) -> dict[str, Any]:
        request = evidence["request"]
        scopes_by_id = {s["scope_id"]: s for s in evidence["scopes"]}
        limits_map = evidence["limits_map"]
        creatives = evidence["creatives"]

        per_ad_val, default_val, incentive = extract_unit_values(request, limits_map)

        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for d in evidence["deliveries"]:
            grouped[(d["ad_id"], d["scope_id"])].append(d)

        placements: list[dict[str, Any]] = []
        for (ad_id, scope_id), deliv_list in grouped.items():
            sc = scopes_by_id.get(scope_id, {})
            ad_meta = creatives.get(ad_id, {})
            unit_val = per_ad_val.get(ad_id, default_val)

            metrics = compute_placement_metrics(
                deliveries=deliv_list,
                outcomes_by_delivery=evidence["outcomes_by_delivery"],
                secondaries_by_delivery=evidence["secondaries_by_delivery"],
                request=request,
                unit_value_usd=unit_val,
                incentive_cost_usd=incentive,
            )

            lim_info = limits_map.get((scope_id, ad_id), {})
            latest_lim = lim_info.get("latest_active")

            vsegs = []
            for d in deliv_list:
                vsegs.extend(evidence["video_segments"].get(d["delivery_id"], []))

            placements.append({
                "ad_id": ad_id,
                "scope_id": scope_id,
                "scope": sc,
                "eligible": sc.get("eligible") == 1,
                "ad_source": ad_meta.get("ad_source", "campaign"),
                "deliveries": deliv_list,
                "video_segments": vsegs,
                "unit_value_usd": unit_val,
                "incentive_cost_usd": incentive,
                "metrics": metrics,
                "ad_limit": latest_lim,
                "effective_ad_max_spend_usd": latest_lim.get("max_spend_usd") if latest_lim else None,
                "remaining_capacity": latest_lim.get("remaining_capacity") if latest_lim else None,
                "ad_limit_reason": latest_lim.get("reason") if latest_lim else None,
                "creative_cleared": True,
                "creative_clearance_reason": None,
                "creative_edit_required": None,
            })

        placements.sort(key=lambda p: (0 if p["eligible"] else 1, p["scope_id"], p["ad_id"]))

        explicit_analyses = []
        for ex in evidence.get("explicit_deliveries", []):
            d = ex["delivery"]
            out = ex["outcome"]
            sec = ex["secondary"]
            explicit_analyses.append({
                "delivery_id": d["delivery_id"],
                "ad_id": d["ad_id"],
                "scope_id": d["scope_id"],
                "eligible": (ex.get("scope") or {}).get("eligible") == 1,
                "spend_usd": d.get("spend_usd"),
                "clicks": d.get("clicks"),
                "outcome_status": out["status"],
                "funnel_event": out.get("funnel_event"),
                "funnel_count": out.get("funnel_count"),
                "funnel_definition": out.get("funnel_definition"),
                "secondary_status": sec["status"],
            })

        return {
            "placements": placements,
            "explicit_deliveries": explicit_analyses,
            "default_unit_value_usd": default_val,
            "per_ad_unit_values": per_ad_val,
            "incentive_cost_usd": incentive,
        }
