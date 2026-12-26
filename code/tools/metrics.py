"""Deterministic metric calculation, temporal cutoff filtering, and sensitivity analysis."""

from __future__ import annotations

import math
from typing import Any


def check_operator(value: float | None, operator: str, limit: float | None) -> bool | None:
    """Evaluate a secondary metric limit check (`<=`, `<`, `>=`, `>`)."""
    if value is None or limit is None:
        return None
    op = (operator or "<=").strip()
    if op == "<=":
        return value <= limit + 1e-9
    if op == "<":
        return value < limit - 1e-9
    if op == ">=":
        return value >= limit - 1e-9
    if op == ">":
        return value > limit + 1e-9
    if op in ("=", "=="):
        return abs(value - limit) <= 1e-9
    raise ValueError(f"Unsupported secondary operator: {operator}")


def select_latest_by_cutoff(
    rows: list[dict[str, Any]],
    as_of: str,
    id_field: str,
    date_fields: tuple[str, ...] = ("reported_on",),
) -> dict[str, Any] | None:
    """Return the latest row whose date fields are all <= as_of."""
    eligible: list[dict[str, Any]] = []
    for row in rows:
        ok = True
        for df in date_fields:
            val = row.get(df)
            if val is not None and str(val).strip() and str(val) > as_of:
                ok = False
                break
        if ok:
            eligible.append(row)
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda r: tuple(str(r.get(df) or "") for df in date_fields) + (str(r.get(id_field) or ""),),
    )


def resolve_delivery_outcome(
    outcome_rows: list[dict[str, Any]],
    as_of: str,
    success_event: str | None = None,
) -> dict[str, Any]:
    """Resolve the qualifying outcome and funnel snapshots for a single delivery at as_of."""
    visible = [o for o in outcome_rows if (o.get("reported_on") or "") <= as_of]
    funnel_rows = [o for o in visible if o.get("stage") == "funnel"]
    outcome_stage = [o for o in visible if o.get("stage") == "outcome"]

    if success_event:
        matched = [o for o in outcome_stage if o.get("event") == success_event]
        if matched:
            outcome_stage = matched

    latest_funnel = select_latest_by_cutoff(funnel_rows, as_of, "report_id")
    latest_outcome = select_latest_by_cutoff(outcome_stage, as_of, "report_id")

    if latest_outcome is None:
        return {
            "status": "unavailable",
            "count": None,
            "settles_on": None,
            "report_id": None,
            "measurement_definition": None,
            "funnel_report_id": latest_funnel.get("report_id") if latest_funnel else None,
            "funnel_event": latest_funnel.get("event") if latest_funnel else None,
            "funnel_count": latest_funnel.get("count") if latest_funnel else None,
            "funnel_definition": latest_funnel.get("measurement_definition") if latest_funnel else None,
            "visible_report_ids": [o["report_id"] for o in visible],
        }

    count = latest_outcome.get("count")
    mdef = latest_outcome.get("measurement_definition") or ""
    settles_on = latest_outcome.get("settles_on")

    if count is None:
        status = "pending"
    elif any(tok in mdef.lower() for tok in ("incomplete", "partial", "placeholder")):
        status = "partial_window"
    else:
        status = "confirmed"

    return {
        "status": status,
        "count": int(count) if count is not None else None,
        "settles_on": settles_on,
        "report_id": latest_outcome.get("report_id"),
        "event": latest_outcome.get("event"),
        "reported_on": latest_outcome.get("reported_on"),
        "measurement_definition": mdef or None,
        "funnel_report_id": latest_funnel.get("report_id") if latest_funnel else None,
        "funnel_event": latest_funnel.get("event") if latest_funnel else None,
        "funnel_count": latest_funnel.get("count") if latest_funnel else None,
        "funnel_definition": latest_funnel.get("measurement_definition") if latest_funnel else None,
        "visible_report_ids": [o["report_id"] for o in visible],
    }


def resolve_delivery_secondary(
    secondary_rows: list[dict[str, Any]],
    as_of: str,
    secondary_metric: str | None = None,
) -> dict[str, Any]:
    """Resolve the secondary metric snapshot for a single delivery at as_of."""
    visible = [s for s in secondary_rows if (s.get("reported_on") or "") <= as_of]
    if secondary_metric:
        matched = [s for s in visible if s.get("metric") == secondary_metric]
        if matched:
            visible = matched

    latest = select_latest_by_cutoff(visible, as_of, "report_id")
    if latest is None:
        return {
            "status": "unavailable",
            "numerator": None,
            "denominator": None,
            "value_pct": None,
            "exact_pct": None,
            "settles_on": None,
            "report_id": None,
            "window_days": None,
        }

    num = latest.get("numerator")
    den = latest.get("denominator")
    settles_on = latest.get("settles_on")

    if num is None:
        return {
            "status": "pending",
            "numerator": None,
            "denominator": int(den) if den is not None else None,
            "value_pct": None,
            "exact_pct": None,
            "settles_on": settles_on,
            "report_id": latest.get("report_id"),
            "window_days": latest.get("window_days"),
            "reported_on": latest.get("reported_on"),
        }

    if den is None or den <= 0:
        return {
            "status": "unavailable",
            "numerator": int(num),
            "denominator": int(den) if den is not None else None,
            "value_pct": None,
            "exact_pct": None,
            "settles_on": settles_on,
            "report_id": latest.get("report_id"),
            "window_days": latest.get("window_days"),
            "reported_on": latest.get("reported_on"),
        }

    exact_pct = 100.0 * float(num) / float(den)
    return {
        "status": "confirmed",
        "numerator": int(num),
        "denominator": int(den),
        "value_pct": round(exact_pct, 2),
        "exact_pct": exact_pct,
        "settles_on": settles_on,
        "report_id": latest.get("report_id"),
        "window_days": latest.get("window_days"),
        "reported_on": latest.get("reported_on"),
    }


def compute_placement_metrics(
    deliveries: list[dict[str, Any]],
    outcomes_by_delivery: dict[str, list[dict[str, Any]]],
    secondaries_by_delivery: dict[str, list[dict[str, Any]]],
    request: dict[str, Any],
    unit_value_usd: float | None = None,
    incentive_cost_usd: float = 0.0,
) -> dict[str, Any]:
    """Aggregate delivery, primary outcome, and secondary metric evidence for an (ad_id, scope_id) pair."""
    as_of = request["as_of"]
    objective = request["objective"]
    success_event = request.get("success_event")
    sec_name = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = float(request["secondary_limit_pct"])

    total_spend = sum(float(d.get("spend_usd") or 0.0) for d in deliveries)
    total_impressions = sum(int(d.get("impressions") or 0) for d in deliveries)
    total_clicks = sum(int(d.get("clicks") or 0) for d in deliveries)
    total_interactions = sum(int(d.get("interactions") or 0) for d in deliveries)

    out_parts = [
        resolve_delivery_outcome(outcomes_by_delivery.get(d["delivery_id"], []), as_of, success_event)
        for d in deliveries
    ]
    sec_parts = [
        resolve_delivery_secondary(secondaries_by_delivery.get(d["delivery_id"], []), as_of, sec_name)
        for d in deliveries
    ]

    out_statuses = [p["status"] for p in out_parts]
    if all(st == "confirmed" for st in out_statuses) and out_parts:
        qualifying_outcomes: int | None = sum(int(p["count"]) for p in out_parts)
        outcome_status = "confirmed"
    elif "pending" in out_statuses:
        qualifying_outcomes = None
        outcome_status = "pending"
    elif "partial_window" in out_statuses:
        confirmed_or_partial = [p["count"] for p in out_parts if p["count"] is not None]
        qualifying_outcomes = sum(int(c) for c in confirmed_or_partial) if len(confirmed_or_partial) == len(out_parts) else None
        outcome_status = "partial_window"
    else:
        qualifying_outcomes = None
        outcome_status = "unavailable"

    primary_value: float | int | None = None
    primary_status = outcome_status
    if objective == "cost_per_outcome":
        primary_unit = "USD"
        if outcome_status in ("confirmed", "partial_window") and qualifying_outcomes and qualifying_outcomes > 0:
            primary_value = round(total_spend / qualifying_outcomes, 2)
        elif outcome_status == "confirmed" and qualifying_outcomes == 0:
            primary_status = "unavailable"
            primary_value = None
    elif objective == "max_confirmed_outcomes":
        primary_unit = "count"
        if outcome_status in ("confirmed", "partial_window") and qualifying_outcomes is not None:
            primary_value = int(qualifying_outcomes)
    elif objective == "net_value":
        primary_unit = "USD"
        if outcome_status in ("confirmed", "partial_window") and qualifying_outcomes is not None and unit_value_usd is not None:
            net_unit = float(unit_value_usd) - float(incentive_cost_usd or 0.0)
            primary_value = round(qualifying_outcomes * net_unit - total_spend, 2)
        elif unit_value_usd is None and outcome_status == "confirmed":
            primary_status = "unavailable"
            primary_value = None
    else:
        primary_unit = "USD"

    sec_statuses = [p["status"] for p in sec_parts]
    if all(st == "confirmed" for st in sec_statuses) and sec_parts:
        sec_num: int | None = sum(int(p["numerator"]) for p in sec_parts)
        sec_den: int | None = sum(int(p["denominator"]) for p in sec_parts)
        if sec_den and sec_den > 0:
            exact_sec_pct = 100.0 * sec_num / sec_den
            sec_val = round(exact_sec_pct, 2)
            sec_status = "confirmed"
            meets_limit = check_operator(exact_sec_pct, sec_op, sec_limit)
        else:
            sec_val = None
            sec_status = "unavailable"
            meets_limit = None
    elif "pending" in sec_statuses:
        sec_num = None
        dens = [p["denominator"] for p in sec_parts if p.get("denominator") is not None]
        sec_den = sum(int(x) for x in dens) if dens else None
        sec_val = None
        sec_status = "pending"
        meets_limit = None
    else:
        sec_num = None
        sec_den = None
        sec_val = None
        sec_status = "unavailable"
        meets_limit = None

    outcomes_per_dollar = (
        float(qualifying_outcomes) / total_spend
        if qualifying_outcomes is not None and total_spend > 0
        else None
    )
    net_value_per_dollar = (
        float(primary_value) / total_spend
        if objective == "net_value" and primary_value is not None and total_spend > 0
        else None
    )
    cushion_pct = (
        round(sec_limit - sec_val, 2) if sec_val is not None and sec_op in ("<=", "<")
        else round(sec_val - sec_limit, 2) if sec_val is not None and sec_op in (">=", ">")
        else None
    )
    one_more_failure_pct = (
        round(100.0 * (sec_num + 1) / sec_den, 2)
        if sec_num is not None and sec_den and sec_op in ("<=", "<")
        else round(100.0 * max(0, sec_num - 1) / sec_den, 2)
        if sec_num is not None and sec_den and sec_op in (">=", ">")
        else None
    )
    max_tolerable_failures = (
        math.floor(sec_limit / 100.0 * sec_den + 1e-9)
        if sec_den and sec_op == "<="
        else None
    )

    return {
        "spend_usd": round(total_spend, 2),
        "impressions": total_impressions,
        "clicks": total_clicks,
        "interactions": total_interactions,
        "ctr_pct": round(100.0 * total_clicks / total_impressions, 2) if total_impressions > 0 else None,
        "qualifying_outcomes": qualifying_outcomes,
        "outcomes_per_dollar": outcomes_per_dollar,
        "net_value_per_dollar": net_value_per_dollar,
        "primary": {
            "name": objective,
            "value": primary_value,
            "unit": primary_unit,
            "status": primary_status,
        },
        "secondary": {
            "name": sec_name,
            "value": sec_val,
            "unit": "percent",
            "status": sec_status,
            "operator": sec_op,
            "limit": sec_limit,
            "meets_limit": meets_limit,
            "numerator": sec_num,
            "denominator": sec_den,
        },
        "sensitivity": {
            "cushion_pct": cushion_pct,
            "one_more_event_pct": one_more_failure_pct,
            "one_more_event_passes": check_operator(
                100.0 * (sec_num + 1) / sec_den if sec_op in ("<=", "<") else 100.0 * max(0, sec_num - 1) / sec_den,
                sec_op,
                sec_limit,
            )
            if sec_num is not None and sec_den
            else None,
            "max_tolerable_failures": max_tolerable_failures,
        },
        "outcome_parts": out_parts,
        "secondary_parts": sec_parts,
        "delivery_ids": [d["delivery_id"] for d in deliveries],
    }


def calculate_marketing_metrics(data: dict[str, Any]) -> dict[str, Any]:
    """Generic metrics calculator over raw delivery/outcome/secondary dicts (Phase 3 tool contract)."""
    spend = float(data.get("spend_usd") or 0.0)
    impressions = int(data.get("impressions") or 0)
    clicks = int(data.get("clicks") or 0)
    outcomes = data.get("qualifying_outcomes")
    sec_num = data.get("secondary_numerator")
    sec_den = data.get("secondary_denominator")
    unit_value = data.get("outcome_value_usd")
    incentive = float(data.get("incentive_cost_usd") or 0.0)

    cpo = round(spend / outcomes, 2) if outcomes and outcomes > 0 else None
    net_val = (
        round(float(outcomes) * (float(unit_value) - incentive) - spend, 2)
        if outcomes is not None and unit_value is not None
        else None
    )
    sec_rate = round(100.0 * float(sec_num) / float(sec_den), 2) if sec_num is not None and sec_den and sec_den > 0 else None
    return {
        "spend_usd": round(spend, 2),
        "impressions": impressions,
        "clicks": clicks,
        "ctr_pct": round(100.0 * clicks / impressions, 2) if impressions > 0 else None,
        "cvr_pct": round(100.0 * outcomes / clicks, 2) if outcomes is not None and clicks > 0 else None,
        "qualifying_outcomes": outcomes,
        "cost_per_outcome_usd": cpo,
        "net_value_usd": net_val,
        "secondary_rate_pct": sec_rate,
    }
