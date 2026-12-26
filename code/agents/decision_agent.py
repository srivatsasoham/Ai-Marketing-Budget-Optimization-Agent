"""Marketing Decision Agent (Phase 2 & Phase 4)."""

from __future__ import annotations

import json
from typing import Any

from code.agents.creative_agent import CreativeAgent
from code.agents.experiment_agent import ExperimentAgent
from code.agents.llm_client import LLMClient
from code.optimization.budget_optimizer import _clean_number, optimize_budget


class DecisionAgent:
    """Combines brief, performance, creative, and optimization outputs into the final campaign plan."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client

    def run(
        self,
        evidence: dict[str, Any],
        brief_ctx: dict[str, Any],
        perf_ctx: dict[str, Any],
        creative_ctx: dict[str, Any],
        creative_agent: CreativeAgent,
        experiment_agent: ExperimentAgent,
    ) -> dict[str, Any]:
        request = evidence["request"]
        placements = perf_ctx["placements"]

        opt_res = optimize_budget(
            request=request,
            scopes=evidence["scopes"],
            placements=placements,
            limits_map=evidence["limits_map"],
        )
        allocations = opt_res["allocations"]
        unalloc = opt_res["unallocated_budget_usd"]

        creative_recs = creative_agent.recommend_edits(
            request=request,
            brief_ctx=brief_ctx,
            placements=placements,
            creative_ctx=creative_ctx,
            allocations=allocations,
        )

        comparisons = experiment_agent.run(
            evidence=evidence,
            brief_ctx=brief_ctx,
            placements=placements,
            creative_recs=creative_recs,
            unallocated_budget_usd=float(unalloc),
        )

        decision_metrics = self._build_decision_metrics(placements, opt_res["mode"])
        evidence_refs = self._build_evidence_refs(
            evidence=evidence,
            brief_ctx=brief_ctx,
            perf_ctx=perf_ctx,
            creative_recs=creative_recs,
            allocations=allocations,
        )
        rationale = self._build_rationale(
            request=request,
            brief_ctx=brief_ctx,
            perf_ctx=perf_ctx,
            creative_ctx=creative_ctx,
            opt_res=opt_res,
            creative_recs=creative_recs,
            comparisons=comparisons,
        )

        if self.llm.config.use_llm:
            polished = self._maybe_polish_with_llm(
                request=request,
                allocations=allocations,
                unalloc=unalloc,
                decision_metrics=decision_metrics,
                creative_recs=creative_recs,
                comparisons=comparisons,
                draft_rationale=rationale,
            )
            if polished and isinstance(polished.get("rationale"), str) and polished["rationale"].strip():
                rationale = polished["rationale"].strip()

        return {
            "case_id": request["case_id"],
            "allocations": allocations,
            "unallocated_budget_usd": unalloc,
            "decision_metrics": decision_metrics,
            "creative_recommendations": creative_recs,
            "comparisons": comparisons,
            "evidence_refs": evidence_refs,
            "rationale": rationale,
            "mode": opt_res["mode"],
            "mutually_exclusive_blocks": opt_res["mutually_exclusive_blocks"],
        }

    @staticmethod
    def _build_decision_metrics(placements: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
        """Build decision_metrics_json entries for all eligible placements (and fallback if none)."""
        elig_placements = [p for p in placements if p["eligible"]]
        target_list = elig_placements if elig_placements else placements

        items: list[dict[str, Any]] = []
        for p in target_list:
            m = p["metrics"]
            primary = dict(m["primary"])
            sec = dict(m["secondary"])
            sec_out: dict[str, Any] = {
                "name": sec["name"],
                "value": sec["value"],
                "unit": sec["unit"],
                "status": sec["status"],
                "operator": sec["operator"],
                "limit": _clean_number(sec["limit"]),
                "meets_limit": sec["meets_limit"],
            }
            if sec.get("numerator") is not None and sec.get("denominator") is not None:
                sec_out["numerator"] = sec["numerator"]
                sec_out["denominator"] = sec["denominator"]

            if mode in ("indivisible_blocks", "full_budget_alternatives") and p.get("projected_block"):
                pb = p["projected_block"]
                if "projected_net_value_usd" in pb:
                    primary = {
                        "name": "net_value",
                        "unit": "USD",
                        "value": pb["projected_net_value_usd"],
                        "status": "projected",
                    }
                elif "projected_outcomes" in pb:
                    primary = {
                        "name": primary["name"],
                        "unit": "count",
                        "value": pb["projected_outcomes"],
                        "status": "projected",
                    }

            items.append({
                "ad_variant_id": p["ad_id"],
                "scope": {"scope_id": p["scope_id"]},
                "spend_usd": m["spend_usd"],
                "qualifying_outcomes": m["qualifying_outcomes"],
                "primary": primary,
                "secondary": sec_out,
            })
        return items

    @staticmethod
    def _build_evidence_refs(
        evidence: dict[str, Any],
        brief_ctx: dict[str, Any],
        perf_ctx: dict[str, Any],
        creative_recs: list[dict[str, Any]],
        allocations: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        refs: list[dict[str, str]] = []
        seen: set[str] = set()

        def add_ref(source_id: str | None, detail: str) -> None:
            if not source_id or source_id in seen:
                return
            seen.add(source_id)
            refs.append({"source_id": source_id, "detail": detail})

        req = evidence["request"]
        add_ref(
            req["case_id"],
            f"Objective {req['objective']}, budget ${req['budget_usd']}, secondary {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%, as_of {req['as_of']}.",
        )

        for sc in evidence["scopes"]:
            elig_str = "Eligible" if sc.get("eligible") == 1 else "Ineligible"
            cap_str = f"spend cap ${sc['max_spend_usd']}" if sc.get("max_spend_usd") is not None else "no scope spend cap"
            add_ref(sc["scope_id"], f"{elig_str} placement in {sc['region']} ({sc['channel']}, {cap_str}).")

        for ab in evidence.get("ab_tests", []):
            add_ref(ab["comparison_id"], f"Completed A/B comparison reported by {req['as_of']}.")

        funded_pairs = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
        for p in perf_ctx["placements"]:
            aid, sid = p["ad_id"], p["scope_id"]
            if p.get("ad_limit"):
                lim = p["ad_limit"]
                add_ref(lim["limit_id"], f"{aid} in {sid}: max_spend=${lim['max_spend_usd']} ({(lim.get('reason') or '')[:120]}).")

            m = p["metrics"]
            for op in m["outcome_parts"]:
                if op.get("report_id"):
                    add_ref(
                        op["report_id"],
                        f"{p['scope'].get('region')} outcome report for {aid}: status={op['status']}, count={op['count']}.",
                    )
                elif op.get("funnel_report_id"):
                    add_ref(
                        op["funnel_report_id"],
                        f"{p['scope'].get('region')} funnel-only report for {aid}: {op.get('funnel_event')}={op.get('funnel_count')}.",
                    )
            for sp in m["secondary_parts"]:
                if sp.get("report_id"):
                    if sp["status"] == "confirmed":
                        add_ref(
                            sp["report_id"],
                            f"{req['secondary_metric']} for {aid} in {p['scope'].get('region')}: {sp['numerator']}/{sp['denominator']} ({sp['value_pct']}%).",
                        )
                    else:
                        add_ref(
                            sp["report_id"],
                            f"{req['secondary_metric']} for {aid} in {p['scope'].get('region')} is {sp['status']} (settles {sp.get('settles_on')}).",
                        )

            if (aid, sid) in funded_pairs or p["eligible"]:
                for d in p["deliveries"]:
                    add_ref(
                        d["delivery_id"],
                        f"{aid} ran in {p['scope'].get('region')} on {d['delivery_date']} (${d['spend_usd']} spent, {d['impressions']} impr, {d['clicks']} clicks).",
                    )

        for ex in perf_ctx.get("explicit_deliveries", []):
            add_ref(
                ex["delivery_id"],
                f"Referenced delivery {ex['delivery_id']} ({ex['ad_id']} in {ex['scope_id']}, eligible={ex['eligible']}, outcome_status={ex['outcome_status']}).",
            )

        for rec in creative_recs:
            sid = rec.get("source_id")
            if sid:
                add_ref(sid, f"Creative evidence supporting {rec['element']} recommendation: {rec['proposed_change']}")

        if brief_ctx["directives"]["asks_for_peer_benchmark"]:
            for pa in evidence.get("peer_ads", []):
                cr = pa["creative"]
                add_ref(cr["ad_id"], f"Peer creative ({cr['brand']}): {(cr.get('ad_copy') or '')[:120]}")

        return refs

    @staticmethod
    def _build_rationale(
        request: dict[str, Any],
        brief_ctx: dict[str, Any],
        perf_ctx: dict[str, Any],
        creative_ctx: dict[str, Any],
        opt_res: dict[str, Any],
        creative_recs: list[dict[str, Any]],
        comparisons: list[dict[str, Any]],
    ) -> str:
        allocs = opt_res["allocations"]
        unalloc = opt_res["unallocated_budget_usd"]
        placements = perf_ctx["placements"]
        scopes_by_id = {s["scope_id"]: s for s in brief_ctx["eligible_scopes"] + brief_ctx["ineligible_scopes"]}
        parts: list[str] = []

        if allocs:
            funded_desc = []
            for a in allocs:
                sid = a["scope"]["scope_id"]
                aid = a["ad_variant_id"]
                reg = scopes_by_id.get(sid, {}).get("region", sid)
                p = next((x for x in placements if x["ad_id"] == aid and x["scope_id"] == sid), None)
                if p:
                    m = p["metrics"]
                    sec = m["secondary"]
                    prim = m["primary"]
                    if opt_res["mode"] in ("indivisible_blocks", "full_budget_alternatives") and p.get("projected_block"):
                        pb = p["projected_block"]
                        if "projected_net_value_usd" in pb:
                            funded_desc.append(
                                f"{aid} in {reg} (${a['allocation_usd']}, projected {pb['projected_outcomes']} outcomes, net value ${pb['projected_net_value_usd']}, {sec['name']} {sec['value']}%)"
                            )
                        else:
                            funded_desc.append(
                                f"{aid} in {reg} (${a['allocation_usd']}, projected {pb['projected_outcomes']} outcomes, {sec['name']} {sec['value']}%)"
                            )
                    else:
                        funded_desc.append(
                            f"{aid} in {reg} (${a['allocation_usd']}, {prim['name']}={prim['value']} {prim['unit']}, {sec['name']}={sec['value']}%)"
                        )
                else:
                    funded_desc.append(f"{aid} in {reg} (${a['allocation_usd']})")
            parts.append("Fund " + "; ".join(funded_desc) + ".")
        else:
            parts.append(f"Hold rollout and leave ${unalloc} unallocated because no eligible placement clears all constraints at {request['as_of']}.")

        excl_notes: list[str] = []
        for p in placements:
            if not p["eligible"]:
                continue
            aid = p["ad_id"]
            reg = p["scope"].get("region", p["scope_id"])
            m = p["metrics"]
            sec = m["secondary"]
            if any(a["ad_variant_id"] == aid and a["scope"]["scope_id"] == p["scope_id"] for a in allocs):
                continue
            if not p.get("creative_cleared", True):
                excl_notes.append(f"{aid} ({reg}) excluded by creative clearance ({p['creative_clearance_reason']})")
            elif sec["status"] == "pending":
                excl_notes.append(f"{aid} ({reg}) secondary metric is pending at cutoff")
            elif sec["meets_limit"] is False:
                excl_notes.append(f"{aid} ({reg}) violates {sec['name']} ({sec['value']}% vs {sec['operator']} {sec['limit']}%)")
            elif p.get("remaining_capacity") == 0 or p.get("effective_ad_max_spend_usd") == 0:
                excl_notes.append(f"{aid} ({reg}) has zero remaining capacity/spend cap")
        if excl_notes:
            parts.append("Excluded: " + "; ".join(excl_notes[:3]) + ".")

        if brief_ctx["ineligible_scopes"]:
            inelig_regs = sorted({s.get("region", s["scope_id"]) for s in brief_ctx["ineligible_scopes"]})
            parts.append(f"Ineligible scopes ({', '.join(inelig_regs)}) cannot be funded.")

        if brief_ctx["directives"]["asks_for_next_dollar_room"] and opt_res.get("remaining_scope_room"):
            room_strs = [
                f"{scopes_by_id.get(sid, {}).get('region', sid)} (${amt} left)"
                for sid, amt in opt_res["remaining_scope_room"].items()
            ]
            parts.append("Remaining market headroom: " + ", ".join(room_strs) + ".")

        if brief_ctx["directives"]["asks_for_sensitivity"] and allocs:
            for a in allocs[:2]:
                p = next((x for x in placements if x["ad_id"] == a["ad_variant_id"] and x["scope_id"] == a["scope"]["scope_id"]), None)
                if p:
                    sens = p["metrics"]["sensitivity"]
                    if sens["one_more_event_pct"] is not None:
                        parts.append(
                            f"Sensitivity for {p['ad_id']} ({p['scope'].get('region')}): cushion {sens['cushion_pct']} pp; +1/-1 event shifts rate to {sens['one_more_event_pct']}% ({'passes' if sens['one_more_event_passes'] else 'fails'})."
                        )

        if brief_ctx["directives"]["asks_for_peer_benchmark"] and creative_ctx["peer_insights"]:
            peer = creative_ctx["peer_insights"][0]
            parts.append(
                f"Peer {peer['brand']} ({peer['ad_id']}) bundles {', '.join(peer['bundled_incentives']) or 'separate offers'}, so its metrics are not a direct benchmark."
            )

        for ex in perf_ctx.get("explicit_deliveries", []):
            if ex["outcome_status"] == "unavailable":
                parts.append(
                    f"Referenced {ex['delivery_id']} only reports funnel activity ({ex['funnel_event']}={ex['funnel_count']}) in an {'eligible' if ex['eligible'] else 'ineligible'} scope, not qualifying outcomes."
                )

        if comparisons:
            for c in comparisons:
                if c["status"] == "proposed":
                    feas = []
                    if "fits_budget" in c:
                        feas.append(f"fits_budget={c['fits_budget']} (${c.get('estimated_cost_usd')} vs ${c.get('available_for_test_usd')} left)")
                    if "fits_deadline" in c:
                        feas.append(f"fits_deadline={c['fits_deadline']}")
                    parts.append(f"Proposed test ({', '.join(c['varied'])})" + (f" [{', '.join(feas)}]" if feas else "") + ".")

        if unalloc > 0 and allocs:
            parts.append(f"Leave ${unalloc} unallocated after caps.")

        return " ".join(parts)

    def _maybe_polish_with_llm(
        self,
        request: dict[str, Any],
        allocations: list[dict[str, Any]],
        unalloc: float | int,
        decision_metrics: list[dict[str, Any]],
        creative_recs: list[dict[str, Any]],
        comparisons: list[dict[str, Any]],
        draft_rationale: str,
    ) -> dict[str, Any] | None:
        sys_prompt = (
            "You are a Marketing Decision Agent. Write a concise, 2-4 sentence rationale answering the client's question. "
            "Do NOT alter any numbers, ad IDs, scope IDs, or dates. Return JSON: {\"rationale\": \"...\"}."
        )
        user_prompt = json.dumps({
            "question": request["question"],
            "as_of": request["as_of"],
            "allocations": allocations,
            "unallocated_budget_usd": unalloc,
            "creative_recommendations": creative_recs,
            "comparisons": comparisons,
            "draft_rationale": draft_rationale,
        }, ensure_ascii=False)
        return self.llm.generate_json(sys_prompt, user_prompt, max_tokens=250)
