"""Objective-aware constrained marketing budget optimizer (Phase 6)."""

from __future__ import annotations

import math
import re
from typing import Any


def _clean_number(val: float) -> int | float:
    if abs(val - round(val)) < 1e-6:
        return int(round(val))
    return round(val, 2)


def extract_unit_values(
    request: dict[str, Any],
    limits_map: dict[tuple[str, str], dict[str, Any]],
) -> tuple[dict[str, float], float | None, float]:
    """Extract per-ad or default outcome_value_usd and per-order incentive_cost_usd."""
    per_ad: dict[str, float] = {}
    default_val: float | None = None

    raw_ov = (request.get("outcome_value_usd") or "").strip()
    if raw_ov:
        default_val = float(raw_ov)

    raw_inc = (request.get("incentive_cost_usd") or "").strip()
    incentive = float(raw_inc) if raw_inc else 0.0

    question = request.get("question") or ""
    for m in re.finditer(
        r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per\s+qualifying\s+\w+\s+)?for\s+(ad_\d+)",
        question,
        flags=re.IGNORECASE,
    ):
        per_ad[m.group(2)] = float(m.group(1))

    for (_sid, aid), lim_info in limits_map.items():
        lim = lim_info.get("latest_active")
        if not lim:
            continue
        rs = lim.get("reason") or ""
        m = re.search(r"Contribution\s+is\s+\$([0-9]+(?:\.[0-9]+)?)\s+per\s+qualifying", rs, flags=re.IGNORECASE)
        if m:
            per_ad[aid] = float(m.group(1))

    return per_ad, default_val, incentive


def detect_allocation_mode(request: dict[str, Any], placements: list[dict[str, Any]]) -> str:
    """Detect whether the request is standard fractional allocation, indivisible blocks, or full-budget alternatives."""
    q = (request.get("question") or "").lower()
    if "full-budget alternatives" in q or "use at most one and leave the budget unallocated if neither offers positive net value" in q:
        return "full_budget_alternatives"
    if "book at most one complete block" in q or "no partial blocks" in q:
        return "indivisible_blocks"
    for p in placements:
        rs = (p.get("ad_limit_reason") or "").lower()
        if "signed indivisible booking" in rs or "no partial placement" in rs:
            return "indivisible_blocks"
    return "standard"


def optimize_budget(
    request: dict[str, Any],
    scopes: list[dict[str, Any]],
    placements: list[dict[str, Any]],
    limits_map: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Solve the constrained budget allocation problem across eligible placements."""
    budget = float(request["budget_usd"])
    objective = request["objective"]
    mode = detect_allocation_mode(request, placements)
    _, _default_val, incentive = extract_unit_values(request, limits_map)
    scopes_by_id = {s["scope_id"]: s for s in scopes}

    hold_rollout = budget <= 0

    if mode == "indivisible_blocks":
        return _solve_indivisible_blocks(budget, objective, scopes_by_id, placements, hold_rollout)

    if mode == "full_budget_alternatives":
        return _solve_full_budget_alternatives(budget, scopes_by_id, placements, incentive, hold_rollout)

    eligible_candidates: list[dict[str, Any]] = []
    for p in placements:
        sc = scopes_by_id.get(p["scope_id"], {})
        if sc.get("eligible") != 1:
            continue
        if p.get("ad_source") == "peer":
            continue
        scope_cap = sc.get("max_spend_usd")
        if scope_cap is not None and float(scope_cap) <= 0:
            continue
        ad_cap = p.get("effective_ad_max_spend_usd")
        if ad_cap is not None and float(ad_cap) <= 0:
            continue
        if p.get("remaining_capacity") == 0:
            continue
        if not p.get("creative_cleared", True):
            continue

        sec = p["metrics"]["secondary"]
        if sec.get("status") != "confirmed" or sec.get("meets_limit") is not True:
            continue

        prim = p["metrics"]["primary"]
        if prim.get("status") != "confirmed" or prim.get("value") is None:
            continue

        if objective == "net_value":
            nv_per_dollar = p["metrics"].get("net_value_per_dollar")
            if nv_per_dollar is None or nv_per_dollar <= 0:
                continue
            score = (nv_per_dollar, float(prim["value"]), -(p["metrics"].get("spend_usd") or 0))
        elif objective == "cost_per_outcome":
            cpo = float(prim["value"])
            if cpo <= 0:
                continue
            cushion = p["metrics"]["sensitivity"].get("cushion_pct") or 0.0
            q_out = p["metrics"].get("qualifying_outcomes") or 0
            score = (-cpo, float(q_out), float(cushion))
        elif objective == "max_confirmed_outcomes":
            opd = p["metrics"].get("outcomes_per_dollar") or 0.0
            q_out = p["metrics"].get("qualifying_outcomes") or 0
            cushion = p["metrics"]["sensitivity"].get("cushion_pct") or 0.0
            score = (opd, float(q_out), float(cushion))
        else:
            score = (0.0,)

        eligible_candidates.append({
            "placement": p,
            "score": score,
            "scope_cap": float(scope_cap) if scope_cap is not None else None,
            "ad_cap": float(ad_cap) if ad_cap is not None else None,
        })

    eligible_candidates.sort(key=lambda c: c["score"], reverse=True)

    allocations: list[dict[str, Any]] = []
    remaining_budget = budget
    remaining_scope_cap: dict[str, float] = {
        s["scope_id"]: float(s["max_spend_usd"])
        for s in scopes
        if s.get("eligible") == 1 and s.get("max_spend_usd") is not None
    }

    if not hold_rollout and remaining_budget > 1e-6:
        for cand in eligible_candidates:
            if remaining_budget <= 1e-6:
                break
            p = cand["placement"]
            sid = p["scope_id"]
            aid = p["ad_id"]

            cap_bounds = [remaining_budget]
            if sid in remaining_scope_cap:
                cap_bounds.append(remaining_scope_cap[sid])
            if cand["ad_cap"] is not None:
                cap_bounds.append(cand["ad_cap"])

            alloc_amt = min(cap_bounds)
            if alloc_amt <= 1e-6:
                continue

            allocations.append({
                "ad_variant_id": aid,
                "scope": {"scope_id": sid},
                "allocation_usd": _clean_number(alloc_amt),
            })
            remaining_budget -= alloc_amt
            if sid in remaining_scope_cap:
                remaining_scope_cap[sid] = max(0.0, remaining_scope_cap[sid] - alloc_amt)

    unallocated = _clean_number(max(0.0, remaining_budget))
    return {
        "allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "mode": mode,
        "mutually_exclusive_blocks": False,
        "remaining_scope_room": {k: _clean_number(v) for k, v in remaining_scope_cap.items() if v > 1e-6},
        "ranked_candidates": [
            (c["placement"]["ad_id"], c["placement"]["scope_id"], c["score"]) for c in eligible_candidates
        ],
    }


def _solve_indivisible_blocks(
    budget: float,
    objective: str,
    scopes_by_id: dict[str, dict[str, Any]],
    placements: list[dict[str, Any]],
    hold_rollout: bool,
) -> dict[str, Any]:
    """Select at most one indivisible block quote maximizing projected whole outcomes."""
    candidates: list[dict[str, Any]] = []
    for p in placements:
        sc = scopes_by_id.get(p["scope_id"], {})
        if sc.get("eligible") != 1 or p.get("ad_source") == "peer":
            continue
        if p.get("remaining_capacity") == 0 or not p.get("creative_cleared", True):
            continue

        sec = p["metrics"]["secondary"]
        if sec.get("status") != "confirmed" or sec.get("meets_limit") is not True:
            continue

        hist_spend = float(p["metrics"].get("spend_usd") or 0.0)
        hist_outcomes = p["metrics"].get("qualifying_outcomes")
        if hist_spend <= 0 or hist_outcomes is None or p["metrics"]["primary"]["status"] != "confirmed":
            continue

        block_price = p.get("effective_ad_max_spend_usd")
        if block_price is None:
            sc_cap = sc.get("max_spend_usd")
            block_price = float(sc_cap) if sc_cap is not None else budget
        else:
            block_price = float(block_price)

        if block_price <= 0 or block_price > budget + 1e-6:
            continue
        if sc.get("max_spend_usd") is not None and block_price > float(sc["max_spend_usd"]) + 1e-6:
            continue

        proj_outcomes = math.floor((block_price / hist_spend) * float(hist_outcomes) + 1e-9)
        p["projected_block"] = {
            "block_price_usd": _clean_number(block_price),
            "projected_outcomes": int(proj_outcomes),
        }
        if proj_outcomes <= 0:
            continue

        candidates.append({
            "placement": p,
            "block_price": block_price,
            "proj_outcomes": proj_outcomes,
            "eff": proj_outcomes / block_price,
        })

    candidates.sort(key=lambda c: (c["proj_outcomes"], c["eff"], -c["block_price"]), reverse=True)
    allocations: list[dict[str, Any]] = []
    unalloc = budget
    if not hold_rollout and candidates:
        best = candidates[0]
        p = best["placement"]
        allocations.append({
            "ad_variant_id": p["ad_id"],
            "scope": {"scope_id": p["scope_id"]},
            "allocation_usd": _clean_number(best["block_price"]),
        })
        unalloc = budget - best["block_price"]

    return {
        "allocations": allocations,
        "unallocated_budget_usd": _clean_number(max(0.0, unalloc)),
        "mode": "indivisible_blocks",
        "mutually_exclusive_blocks": True,
        "remaining_scope_room": {},
        "ranked_candidates": [
            (c["placement"]["ad_id"], c["placement"]["scope_id"], c["proj_outcomes"]) for c in candidates
        ],
    }


def _solve_full_budget_alternatives(
    budget: float,
    scopes_by_id: dict[str, dict[str, Any]],
    placements: list[dict[str, Any]],
    incentive: float,
    hold_rollout: bool,
) -> dict[str, Any]:
    """Select at most one full-budget alternative with highest positive projected net value."""
    candidates: list[dict[str, Any]] = []
    for p in placements:
        sc = scopes_by_id.get(p["scope_id"], {})
        if sc.get("eligible") != 1 or p.get("ad_source") == "peer":
            continue
        if p.get("remaining_capacity") == 0 or not p.get("creative_cleared", True):
            continue

        sec = p["metrics"]["secondary"]
        if sec.get("status") != "confirmed" or sec.get("meets_limit") is not True:
            continue

        hist_spend = float(p["metrics"].get("spend_usd") or 0.0)
        hist_outcomes = p["metrics"].get("qualifying_outcomes")
        unit_val = p.get("unit_value_usd")
        if hist_spend <= 0 or hist_outcomes is None or unit_val is None or p["metrics"]["primary"]["status"] != "confirmed":
            continue

        res_price = p.get("effective_ad_max_spend_usd")
        if res_price is None:
            res_price = float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else budget
        else:
            res_price = float(res_price)

        if res_price <= 0 or res_price > budget + 1e-6:
            continue

        proj_outcomes = math.floor(res_price * (float(hist_outcomes) / hist_spend) + 1e-9)
        net_unit = float(unit_val) - float(incentive or 0.0)
        proj_net_val = round(proj_outcomes * net_unit - res_price, 2)
        p["projected_block"] = {
            "reservation_price_usd": _clean_number(res_price),
            "projected_outcomes": int(proj_outcomes),
            "net_unit_contribution_usd": round(net_unit, 2),
            "projected_net_value_usd": proj_net_val,
        }
        if proj_net_val > 0:
            candidates.append({
                "placement": p,
                "res_price": res_price,
                "proj_net_val": proj_net_val,
                "proj_outcomes": proj_outcomes,
            })

    candidates.sort(key=lambda c: (c["proj_net_val"], c["proj_outcomes"]), reverse=True)
    allocations: list[dict[str, Any]] = []
    unalloc = budget
    if not hold_rollout and candidates:
        best = candidates[0]
        p = best["placement"]
        allocations.append({
            "ad_variant_id": p["ad_id"],
            "scope": {"scope_id": p["scope_id"]},
            "allocation_usd": _clean_number(best["res_price"]),
        })
        unalloc = budget - best["res_price"]

    return {
        "allocations": allocations,
        "unallocated_budget_usd": _clean_number(max(0.0, unalloc)),
        "mode": "full_budget_alternatives",
        "mutually_exclusive_blocks": True,
        "remaining_scope_room": {},
        "ranked_candidates": [
            (c["placement"]["ad_id"], c["placement"]["scope_id"], c["proj_net_val"]) for c in candidates
        ],
    }
