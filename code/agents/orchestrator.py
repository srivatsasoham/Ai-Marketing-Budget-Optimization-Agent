"""Orchestrator coordinating all 6 specialized marketing optimization agents (Phase 2)."""

from __future__ import annotations

import json
import logging
from typing import Any

from code.agents.brief_agent import BriefAgent
from code.agents.creative_agent import CreativeAgent
from code.agents.decision_agent import DecisionAgent
from code.agents.evaluation_agent import EvaluationAgent
from code.agents.experiment_agent import ExperimentAgent
from code.agents.llm_client import LLMClient, UsageLedger
from code.agents.performance_agent import PerformanceAgent
from code.config.settings import RuntimeConfig
from code.tools.data_retrieval import retrieve_relevant_evidence

logger = logging.getLogger(__name__)


class MarketingOrchestrator:
    """Coordinates retrieval, performance analysis, creative intelligence, optimization, experiments, and evaluation."""

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig.from_env()
        self.ledger = UsageLedger()
        self.llm_client = LLMClient(self.config, self.ledger)

        self.brief_agent = BriefAgent()
        self.performance_agent = PerformanceAgent()
        self.creative_agent = CreativeAgent(self.config)
        self.experiment_agent = ExperimentAgent()
        self.decision_agent = DecisionAgent(self.llm_client)
        self.evaluation_agent = EvaluationAgent()

    def process_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run the full 6-agent pipeline for a single marketing request."""
        evidence = retrieve_relevant_evidence(request)
        brief_ctx = self.brief_agent.run(request, evidence["scopes"])
        perf_ctx = self.performance_agent.run(evidence)
        creative_ctx = self.creative_agent.run(evidence, brief_ctx, perf_ctx["placements"])

        plan = self.decision_agent.run(
            evidence=evidence,
            brief_ctx=brief_ctx,
            perf_ctx=perf_ctx,
            creative_ctx=creative_ctx,
            creative_agent=self.creative_agent,
            experiment_agent=self.experiment_agent,
        )

        verdict = self.evaluation_agent.evaluate_case(
            plan=plan,
            evidence=evidence,
            brief_ctx=brief_ctx,
            perf_ctx=perf_ctx,
        )

        if verdict["verdict"] != "PASS":
            logger.warning("Evaluation flagged %s: %s", request["case_id"], verdict["reasons"])

        trace = {
            "case_id": request["case_id"],
            "campaign_id": request["campaign_id"],
            "as_of": request["as_of"],
            "objective": request["objective"],
            "mode": plan["mode"],
            "scopes_evaluated": len(evidence["scopes"]),
            "placements_evaluated": len(perf_ctx["placements"]),
            "ab_tests_analyzed": sum(1 for c in plan["comparisons"] if c["status"] == "analyzed"),
            "ab_tests_proposed": sum(1 for c in plan["comparisons"] if c["status"] == "proposed"),
            "allocations_count": len(plan["allocations"]),
            "unallocated_budget_usd": plan["unallocated_budget_usd"],
            "evaluator_verdict": verdict["verdict"],
            "evaluator_score": verdict["score"],
            "evaluator_reasons": verdict["reasons"],
        }

        return {
            "plan": plan,
            "verdict": verdict,
            "trace": trace,
        }

    @staticmethod
    def to_csv_row(plan: dict[str, Any]) -> dict[str, Any]:
        """Serialize a plan into compact single-line JSON fields matching the output.csv contract."""
        return {
            "case_id": plan["case_id"],
            "allocations_json": json.dumps(plan["allocations"], ensure_ascii=False, separators=(",", ":")),
            "unallocated_budget_usd": plan["unallocated_budget_usd"],
            "decision_metrics_json": json.dumps(plan["decision_metrics"], ensure_ascii=False, separators=(",", ":")),
            "creative_recommendations_json": json.dumps(
                plan["creative_recommendations"], ensure_ascii=False, separators=(",", ":")
            ),
            "comparisons_json": json.dumps(plan["comparisons"], ensure_ascii=False, separators=(",", ":")),
            "evidence_refs_json": json.dumps(plan["evidence_refs"], ensure_ascii=False, separators=(",", ":")),
            "rationale": plan["rationale"].replace("\n", " ").strip(),
        }
