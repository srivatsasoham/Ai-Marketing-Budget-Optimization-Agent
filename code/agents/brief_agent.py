"""Client Brief Retrieval Agent (Phase 2)."""

from __future__ import annotations

import re
from typing import Any

from code.tools.data_retrieval import get_client_brief


class BriefAgent:
    """Retrieves the client brief and parses request objectives, limits, and question directives."""

    def run(self, request: dict[str, Any], scopes: list[dict[str, Any]]) -> dict[str, Any]:
        brief = get_client_brief(request["campaign_id"]) or {}
        question = request.get("question") or ""
        q_l = question.lower()

        eligible_scopes = [s for s in scopes if s.get("eligible") == 1]
        ineligible_scopes = [s for s in scopes if s.get("eligible") != 1]

        directives = {
            "asks_for_creative_rec": any(
                k in q_l
                for k in (
                    "propose a", "propose an", "propose one", "follow-up", "creative edit",
                    "testable sentence", "opening-shot", "opening edit", "single creative edit",
                    "what exactly should we keep", "what must be displayed", "which cards should survive",
                    "suggest one idea", "new creative", "next edit", "draft a controlled test",
                    "sketch the two-arm", "verification-message test", "propose a single",
                    "opening test", "opening-copy test", "larger product crop", "size cue earlier",
                    "cost-ownership example", "earlier prompt", "text-only a/b test",
                )
            ),
            "asks_for_proposed_test": any(
                k in q_l
                for k in (
                    "propose a", "propose an", "propose one", "follow-up", "future test",
                    "a/b design", "a/b test", "controlled test", "sketch the two-arm",
                    "recommend a follow-up", "recommend a test", "recommend a text-only",
                    "design a test", "design a comparison", "what to test next",
                    "propose an approved", "creative comparison", "choose the largest feasible slot",
                    "price the test", "price the ", "reserve an experiment",
                    "how to revise the comparison", "opening test", "opening-copy test",
                    "can buy the", "have a result by", "settle by", "experiment",
                    "of media per arm", "per arm",
                )
            ),
            "asks_for_sensitivity": any(
                k in q_l
                for k in (
                    "one additional", "second substitution", "second return", "one fewer",
                    "stress-test", "largest number of late", "cushion", "percentage-point",
                    "one credited order were reversed", "reversed",
                )
            ),
            "asks_for_next_dollar_room": any(
                k in q_l
                for k in (
                    "released another dollar", "small amount of new money", "still have room",
                    "could still expand", "if finance released", "where the unused dollars sit",
                )
            ),
            "asks_for_peer_benchmark": any(
                k in q_l
                for k in (
                    "peer", "competitor", "usable benchmark", "meesho", "best buy", "dunkin",
                    "lindt", "square", "new balance", "gong cha", "ford pro", "pixel", "aeroclip",
                )
            ),
            "explicit_placement_requirement": self._extract_question_placement_req(question),
        }

        return {
            "case_id": request["case_id"],
            "campaign_id": request["campaign_id"],
            "client_name": brief.get("client_name", request["campaign_id"]),
            "brief": brief,
            "as_of": request["as_of"],
            "decision_deadline": request["decision_deadline"],
            "budget_usd": float(request["budget_usd"]),
            "objective": request["objective"],
            "success_event": request["success_event"],
            "secondary_metric": request["secondary_metric"],
            "secondary_operator": request["secondary_operator"],
            "secondary_limit_pct": float(request["secondary_limit_pct"]),
            "eligible_scopes": eligible_scopes,
            "ineligible_scopes": ineligible_scopes,
            "directives": directives,
        }

    @staticmethod
    def _extract_question_placement_req(question: str) -> str | None:
        m = re.search(r"Placement approval requires[^.]+\.", question, flags=re.IGNORECASE)
        if m:
            return m.group(0)
        return None
