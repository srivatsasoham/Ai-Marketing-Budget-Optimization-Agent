"""Experiment Recommendation & A/B Comparison Audit Agent (Phase 2)."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from code.tools.metrics import check_operator, resolve_delivery_outcome, resolve_delivery_secondary


def _clean_num(val: float) -> int | float:
    if abs(val - round(val)) < 1e-6:
        return int(round(val))
    return round(val, 2)


def _parse_date(text: str, default_year: int) -> date | None:
    text = text.strip()
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", text)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m2 = re.search(
        r"(January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})(?:,?\s*(\d{4}))?",
        text,
        flags=re.IGNORECASE,
    )
    if m2:
        month_map = {
            "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
            "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
            "august": 8, "aug": 8, "september": 9, "sep": 9, "october": 10, "oct": 10,
            "november": 11, "nov": 11, "december": 12, "dec": 12,
        }
        mo = month_map[m2.group(1).lower()]
        dy = int(m2.group(2))
        yr = int(m2.group(3)) if m2.group(3) else default_year
        return date(yr, mo, dy)
    return None


class ExperimentAgent:
    """Audits completed A/B comparisons and designs budget- & deadline-checked follow-up tests."""

    def run(
        self,
        evidence: dict[str, Any],
        brief_ctx: dict[str, Any],
        placements: list[dict[str, Any]],
        creative_recs: list[dict[str, Any]],
        unallocated_budget_usd: float,
    ) -> list[dict[str, Any]]:
        request = evidence["request"]
        comparisons: list[dict[str, Any]] = []

        for ab in evidence.get("ab_tests", []):
            comparisons.append(self._analyze_ab_test(ab, evidence, request))

        if self._should_propose_test(evidence, brief_ctx, placements, creative_recs, comparisons):
            proposed = self._build_proposed_test(
                evidence=evidence,
                brief_ctx=brief_ctx,
                placements=placements,
                creative_recs=creative_recs,
                available_usd=unallocated_budget_usd,
            )
            if proposed:
                comparisons.append(proposed)

        return comparisons

    def _analyze_ab_test(
        self,
        ab: dict[str, Any],
        evidence: dict[str, Any],
        request: dict[str, Any],
    ) -> dict[str, Any]:
        as_of = request["as_of"]
        sec_metric = request["secondary_metric"]
        sec_op = request["secondary_operator"]
        sec_limit = float(request["secondary_limit_pct"])
        objective = request["objective"]
        success_event = request.get("success_event")

        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in ab["arms"]:
            by_arm[row["arm_id"]].append(row)

        arm_ids = sorted(by_arm.keys())
        arm_summaries: list[str] = []
        confound_notes: list[str] = []
        varied_items: set[str] = set()
        held_fixed_items: set[str] = set()
        arm_ads: dict[str, set[str]] = defaultdict(set)

        from code.tools.data_retrieval import get_datastore
        store = get_datastore()

        for arm_id in arm_ids:
            rows = by_arm[arm_id]
            clean_delivs: list[dict[str, Any]] = []
            excluded_delivs: list[tuple[str, str]] = []

            for r in rows:
                did = r["delivery_id"]
                d = store.deliveries_by_id.get(did)
                if not d:
                    continue
                arm_ads[arm_id].add(d["ad_id"])
                assign_l = (r.get("assignment_method") or "").lower()
                is_confounded_refill = any(
                    k in assign_l
                    for k in (
                        "audience expansion",
                        "recorded separately from the main panel",
                        "repeat shoppers",
                        "no cross-list",
                        "open countertop qr",
                    )
                )
                if is_confounded_refill and len(rows) > 1:
                    excluded_delivs.append((did, "confounded/separate-scope refill excluded from clean pool"))
                elif is_confounded_refill:
                    confound_notes.append(f"{arm_id} ({did}) has assignment caveat (non-random/repeat-shopper overlap)")
                    clean_delivs.append(d)
                else:
                    clean_delivs.append(d)

                if r.get("changed_element"):
                    varied_items.add(r["changed_element"].strip())
                if r.get("held_fixed"):
                    held_fixed_items.add(r["held_fixed"].strip())

            tot_spend = sum(float(d.get("spend_usd") or 0.0) for d in clean_delivs)
            outs = [resolve_delivery_outcome(store.outcomes_by_delivery.get(d["delivery_id"], []), as_of, success_event) for d in clean_delivs]
            secs = [resolve_delivery_secondary(store.secondaries_by_delivery.get(d["delivery_id"], []), as_of, sec_metric) for d in clean_delivs]

            deliv_tag = "+".join(d["delivery_id"] for d in clean_delivs)
            if all(o["status"] == "confirmed" for o in outs) and outs:
                q_cnt = sum(int(o["count"]) for o in outs)
                if objective == "cost_per_outcome" and q_cnt > 0:
                    prim_str = f"${round(tot_spend / q_cnt, 2)} per outcome ({q_cnt} outcomes on ${_clean_num(tot_spend)} spend)"
                else:
                    prim_str = f"{q_cnt} outcomes on ${_clean_num(tot_spend)} spend"
            elif any(o["status"] == "pending" for o in outs):
                prim_str = f"outcome pending (spend ${_clean_num(tot_spend)})"
            else:
                prim_str = f"outcome unavailable (spend ${_clean_num(tot_spend)})"

            if all(s["status"] == "confirmed" for s in secs) and secs:
                num = sum(int(s["numerator"]) for s in secs)
                den = sum(int(s["denominator"]) for s in secs)
                rate = round(100.0 * num / den, 2) if den else None
                passes = check_operator(100.0 * num / den, sec_op, sec_limit) if den else None
                sec_str = f"{rate}% ({num}/{den}, {'passes' if passes else 'fails'} {sec_op} {sec_limit}%)"
            elif any(s["status"] == "pending" for s in secs):
                sec_str = "secondary metric pending"
            else:
                sec_str = "secondary metric unavailable"

            extra = f" [excluded {', '.join(x[0] for x in excluded_delivs)}]" if excluded_delivs else ""
            arm_summaries.append(f"{arm_id} ({deliv_tag}): {prim_str}; {sec_str}{extra}")

        if len(arm_ids) >= 2:
            a1_ads = [evidence["creatives"].get(aid) for aid in arm_ads[arm_ids[0]] if aid in evidence["creatives"]]
            a2_ads = [evidence["creatives"].get(aid) for aid in arm_ads[arm_ids[1]] if aid in evidence["creatives"]]
            if a1_ads and a2_ads:
                c1, c2 = a1_ads[0], a2_ads[0]
                diffs = []
                if (c1.get("ad_copy") or "") != (c2.get("ad_copy") or ""):
                    diffs.append("ad copy")
                if (c1.get("cta") or "") != (c2.get("cta") or ""):
                    diffs.append(f"CTA ({c1.get('cta')} vs {c2.get('cta')})")
                if c1.get("media_rel_paths") != c2.get("media_rel_paths"):
                    diffs.append("creative visual/media")
                if len(diffs) > 1:
                    confound_notes.append(f"multiple elements changed simultaneously ({', '.join(diffs)})")
                    varied_items.update(diffs)

        finding = " ".join(arm_summaries)
        if confound_notes:
            finding += " Caveat: " + "; ".join(confound_notes) + "."

        return {
            "status": "analyzed",
            "comparison_id": ab["comparison_id"],
            "arms": arm_ids,
            "varied": sorted(varied_items) if varied_items else ["creative variant"],
            "held_fixed": sorted(held_fixed_items) if held_fixed_items else ["audience", "placement"],
            "finding": finding,
        }

    def _should_propose_test(
        self,
        evidence: dict[str, Any],
        brief_ctx: dict[str, Any],
        placements: list[dict[str, Any]],
        creative_recs: list[dict[str, Any]],
        analyzed_comps: list[dict[str, Any]],
    ) -> bool:
        request = evidence["request"]
        q_l = (request.get("question") or "").lower()
        m_cond = re.search(
            r"recommend a follow-up creative test for (ad_\d+) only if the current cohort has a settled count of zero",
            q_l,
        )
        if m_cond:
            target_ad = m_cond.group(1)
            for p in placements:
                if p["ad_id"] == target_ad:
                    return p["metrics"]["primary"]["status"] == "confirmed" and p["metrics"]["qualifying_outcomes"] == 0
            return False

        # Trigger if active ad_limits or question explicitly contains test cost/slot specs
        lim_text = " ".join(
            (lim_info["latest_active"].get("reason") or "")
            for lim_info in evidence["limits_map"].values()
            if lim_info.get("latest_active")
        ).lower()
        has_test_spec = any(k in (q_l + " " + lim_text) for k in ("per arm", "each arm", "standard costs", "accelerated costs"))

        if has_test_spec or brief_ctx["directives"]["asks_for_proposed_test"] or creative_recs:
            return True
        if analyzed_comps and ("confound" in analyzed_comps[0]["finding"].lower() or "caveat" in analyzed_comps[0]["finding"].lower()):
            return True
        return False

    def _build_proposed_test(
        self,
        evidence: dict[str, Any],
        brief_ctx: dict[str, Any],
        placements: list[dict[str, Any]],
        creative_recs: list[dict[str, Any]],
        available_usd: float,
    ) -> dict[str, Any] | None:
        request = evidence["request"]
        q = request.get("question") or ""
        sec_metric = request["secondary_metric"]
        sec_op = request["secondary_operator"]
        sec_limit = _clean_num(float(request["secondary_limit_pct"]))

        if creative_recs:
            rec = creative_recs[0]
            aid = rec.get("ad_variant_id") or "current_ad"
            arms = [f"Control: current {aid}", f"Treatment: {rec['proposed_change']}"]
            varied = [rec["element"]]
        else:
            arms = ["Control: current approved creative", "Treatment: isolated single-element creative edit"]
            varied = ["single isolated creative element"]

        held_fixed = ["audience", "placement", "offer", "CTA (unless under test)", "delivery dates", "equal spend per arm"]
        decision_rule = (
            f"Split eligible audience randomly with equal spend per arm. Once results settle, switch to treatment if "
            f"primary objective ({request['objective']}) improves and {sec_metric} remains {sec_op} {sec_limit}%."
        )

        comp: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": arms,
            "varied": varied,
            "held_fixed": held_fixed,
            "decision_rule": decision_rule,
        }

        all_text = q + "\n" + "\n".join(
            (lim_info["latest_active"].get("reason") or "")
            for lim_info in evidence["limits_map"].values()
            if lim_info.get("latest_active")
        )

        slots = self._parse_named_slots(all_text, request)
        if slots:
            for s in slots:
                s["fits_budget"] = available_usd + 1e-6 >= s["estimated_cost_usd"]
            feasible_slots = [s for s in slots if s["sample_feasible"] and s["fits_budget"] and s.get("fits_deadline", True)]
            chosen = max(feasible_slots, key=lambda s: s["needed_per_arm"]) if feasible_slots else slots[0]
            comp["estimated_cost_usd"] = _clean_num(chosen["estimated_cost_usd"])
            comp["available_for_test_usd"] = _clean_num(available_usd)
            comp["fits_budget"] = chosen["fits_budget"]
            if "fits_deadline" in chosen:
                comp["fits_deadline"] = chosen["fits_deadline"]
            comp["slot_assessment"] = "; ".join(s["summary"] for s in slots)
            return comp

        est_cost = self._parse_simple_test_cost(all_text)
        if est_cost is not None:
            comp["estimated_cost_usd"] = _clean_num(est_cost)
            comp["available_for_test_usd"] = _clean_num(available_usd)
            comp["fits_budget"] = available_usd + 1e-6 >= est_cost

        sched = self._parse_simple_schedule(all_text, request)
        if sched is not None:
            comp["fits_deadline"] = sched["fits_deadline"]
            comp["expected_result_date"] = sched["result_date"]
            if not sched["sample_feasible"]:
                comp["fits_deadline"] = False
            comp["schedule_note"] = sched["note"]

        return comp

    @staticmethod
    def _parse_simple_test_cost(text: str) -> float | None:
        m_arm = re.search(
            r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:of\s+media\s+(?:for\s+each\s+arm|per\s+arm)|for\s+each\s+arm|per\s+arm|-per-arm)",
            text,
            flags=re.IGNORECASE,
        )
        if not m_arm:
            return None
        per_arm = float(m_arm.group(1))
        m_setup = re.search(
            r"(?:setup\s+(?:is\s+|charge\s+is\s+)?\$([0-9]+(?:\.[0-9]+)?)|one-time\s+\$([0-9]+(?:\.[0-9]+)?)\s+setup)",
            text,
            flags=re.IGNORECASE,
        )
        setup = float(m_setup.group(1) or m_setup.group(2)) if m_setup else 0.0
        return 2.0 * per_arm + setup

    @staticmethod
    def _parse_simple_schedule(text: str, request: dict[str, Any]) -> dict[str, Any] | None:
        m_need = re.search(
            r"(?:each\s+arm\s+must\s+)?(?:book|takes)\s+(\d+)\s+(?:distinct|unique)\s+eligible\s+[\w\s]+?(?:per\s+arm|[,.])",
            text,
            flags=re.IGNORECASE,
        )
        m_avail = re.search(r"(\d+)\s+available\s+per\s+arm", text, flags=re.IGNORECASE)
        m_rate = re.search(
            r"(?:(?:assign(?:ed)?|room\s+to\s+assign)\s+(\d+)\s+per\s+arm\s+(?:per|each)\s+day|(\d+)\s+assigned\s+per\s+arm\s+(?:per|each)\s+day)",
            text,
            flags=re.IGNORECASE,
        )
        if not (m_need and m_rate):
            return None
        needed = int(m_need.group(1))
        avail = int(m_avail.group(1)) if m_avail else needed
        rate = int(m_rate.group(1) or m_rate.group(2))
        m_rev = re.search(r"allow\s+(?:two|2|(\d+))\s+(?:more\s+)?days?\s+after\s+delivery", text, flags=re.IGNORECASE)
        rev_days = 2 if m_rev and not m_rev.group(1) else (int(m_rev.group(1)) if m_rev else 0)
        m_start = re.search(r"(?:test\s+slot\s+is|begins|start)\s+([A-Za-z]+\s+\d{1,2}|\d{4}-\d{2}-\d{2})", text, flags=re.IGNORECASE)
        as_of_yr = int(request["as_of"][:4])
        start_dt = _parse_date(m_start.group(1), as_of_yr) if m_start else _parse_date(request["as_of"], as_of_yr)
        if start_dt is None:
            return None
        deliv_days = math.ceil(needed / rate)
        res_dt = start_dt + timedelta(days=deliv_days + rev_days)

        m_by = re.search(
            r"(?:(?:report|result|settled?|readout).*?(?:by|on)|review\s+is\s+on)\s+([A-Za-z]+\s+\d{1,2}(?:,?\s*\d{4})?|\d{4}-\d{2}-\d{2})",
            text,
            flags=re.IGNORECASE,
        )
        target_dt = _parse_date(m_by.group(1), as_of_yr) if m_by else _parse_date(request["decision_deadline"], as_of_yr)
        fits_dl = (res_dt <= target_dt) if target_dt else True
        sample_ok = avail >= needed
        return {
            "sample_feasible": sample_ok,
            "result_date": res_dt.isoformat(),
            "fits_deadline": fits_dl and sample_ok,
            "note": f"Start {start_dt.isoformat()} + {deliv_days}d delivery + {rev_days}d review = {res_dt.isoformat()} (avail {avail} vs need {needed} per arm).",
        }

    @staticmethod
    def _parse_named_slots(text: str, request: dict[str, Any]) -> list[dict[str, Any]]:
        if "standard costs" not in text.lower() or "accelerated costs" not in text.lower():
            return []
        as_of_yr = int(request["as_of"][:4])
        m_start = re.search(r"Start\s+([A-Za-z]+\s+\d{1,2}|\d{4}-\d{2}-\d{2})", text, flags=re.IGNORECASE)
        start_dt = _parse_date(m_start.group(1), as_of_yr) if m_start else _parse_date(request["as_of"], as_of_yr)
        m_rev = re.search(r"allow\s+(?:two|2|(\d+))\s+more\s+days", text, flags=re.IGNORECASE)
        rev_days = 2 if m_rev and not m_rev.group(1) else (int(m_rev.group(1)) if m_rev else 2)
        m_by = re.search(r"by\s+([A-Za-z]+\s+\d{1,2}|\d{4}-\d{2}-\d{2})", text, flags=re.IGNORECASE)
        target_dt = _parse_date(m_by.group(1), as_of_yr) if m_by else _parse_date(request["decision_deadline"], as_of_yr)

        slots: list[dict[str, Any]] = []
        for name in ("Standard", "Accelerated"):
            m_seg = re.search(rf"{name}\s+costs\s+([^.]+)\.", text, flags=re.IGNORECASE)
            if not m_seg:
                continue
            seg = m_seg.group(1)
            cost_m = re.search(r"\$([0-9]+(?:\.[0-9]+)?)", seg)
            need_m = re.search(r"needs\s+(\d+)", seg)
            avail_m = re.search(r"(?:has|and\s+has)\s+(\d+)\s+(?:approved\s+unique\s+users|available)", seg)
            rate_m = re.search(r"(?:delivers|can\s+deliver)\s+(\d+)\s+per\s+arm\s+per\s+day", seg)
            if not (cost_m and need_m and avail_m and rate_m):
                continue
            cost = float(cost_m.group(1))
            need = int(need_m.group(1))
            avail = int(avail_m.group(1))
            rate = int(rate_m.group(1))
            deliv_days = math.ceil(need / rate)
            res_dt = start_dt + timedelta(days=deliv_days + rev_days) if start_dt else None
            sample_ok = avail >= need
            fits_dl = (res_dt <= target_dt) if (res_dt and target_dt) else True
            slots.append({
                "name": name,
                "estimated_cost_usd": cost,
                "needed_per_arm": need,
                "available_per_arm": avail,
                "sample_feasible": sample_ok,
                "fits_budget": True,
                "fits_deadline": fits_dl and sample_ok,
                "result_date": res_dt.isoformat() if res_dt else None,
                "summary": f"{name}: ${int(cost)}, {need} needed vs {avail} avail, {deliv_days}+{rev_days}d -> {res_dt.isoformat() if res_dt else 'n/a'}",
            })
        return slots
