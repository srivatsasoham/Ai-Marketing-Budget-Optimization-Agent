"""Comprehensive unit, retrieval, metrics, creative, constraint, adversarial, and integration tests."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code.agents.orchestrator import MarketingOrchestrator
from code.config.settings import DATASET_DIR, OUTPUT_CSV_PATH, RuntimeConfig
from code.tools.creative_analysis import (
    analyze_creative,
    detect_copy_language,
    evaluate_creative_clearance,
    format_timestamp_range,
)
from code.tools.data_retrieval import (
    compare_ad_variants,
    get_ad_performance,
    get_campaign_performance,
    get_client_brief,
    get_creative_details,
    get_datastore,
    get_market_performance,
)
from code.tools.metrics import (
    calculate_marketing_metrics,
    check_operator,
    resolve_delivery_outcome,
    resolve_delivery_secondary,
)
from code.tools.validation import (
    validate_budget_allocation,
    validate_output_csv,
)


class TestDataRetrievalTools(unittest.TestCase):
    def test_get_client_brief(self) -> None:
        brief = get_client_brief("campaign_03")
        self.assertIsNotNone(brief)
        self.assertEqual(brief["campaign_id"], "campaign_03")
        self.assertIn("Starbucks", brief["client_name"])
        by_name = get_client_brief("starbucks")
        self.assertIsNotNone(by_name)
        self.assertEqual(by_name["campaign_id"], "campaign_03")

    def test_missing_brief_returns_none(self) -> None:
        self.assertIsNone(get_client_brief("nonexistent_campaign_999"))

    def test_campaign_market_ad_and_creative_tools(self) -> None:
        camp = get_campaign_performance("campaign_03", as_of="2026-06-05")
        self.assertEqual(camp["campaign_id"], "campaign_03")
        self.assertGreater(len(camp["records"]), 0)

        mkt = get_market_performance("campaign_03", "Seattle", as_of="2026-06-05")
        self.assertGreater(len(mkt["records"]), 0)
        self.assertTrue(all("Seattle" in r["scope"]["region"] for r in mkt["records"]))

        ad_perf = get_ad_performance("ad_13", market="Boston", as_of="2026-06-05")
        self.assertGreater(len(ad_perf), 0)

        cr = get_creative_details("ad_33")
        self.assertIsNotNone(cr)
        self.assertTrue(cr["is_carousel"])
        self.assertEqual(len(cr["media_rel_paths"]), 8)

    def test_compare_ad_variants(self) -> None:
        cmp_res = compare_ad_variants("ad_13", ["ad_12"], case_id="case_01", as_of="2026-06-05")
        self.assertEqual(len(cmp_res["comparisons"]), 1)
        self.assertEqual(cmp_res["comparisons"][0]["comparison_id"], "ab-test_01")


class TestMetricsAndCutoffSafety(unittest.TestCase):
    def test_operators(self) -> None:
        self.assertTrue(check_operator(8.0, "<=", 8.0))
        self.assertFalse(check_operator(8.01, "<=", 8.0))
        self.assertTrue(check_operator(94.0, ">=", 94.0))
        self.assertFalse(check_operator(93.99, ">=", 94.0))

    def test_as_of_cutoff_blocks_future_reports(self) -> None:
        store = get_datastore()
        sec_at_cutoff = resolve_delivery_secondary(store.secondaries_by_delivery["delivery_04"], "2026-06-05")
        self.assertEqual(sec_at_cutoff["status"], "pending")
        self.assertIsNone(sec_at_cutoff["value_pct"])

        sec_after = resolve_delivery_secondary(store.secondaries_by_delivery["delivery_04"], "2026-06-08")
        self.assertEqual(sec_after["status"], "confirmed")
        self.assertEqual(sec_after["value_pct"], 0.0)

    def test_reconciled_snapshot_takes_latest_not_sum(self) -> None:
        rows = [
            {"report_id": "r1", "stage": "outcome", "event": "ev", "count": 140, "reported_on": "2025-11-14", "settles_on": None, "measurement_definition": None},
            {"report_id": "r2", "stage": "outcome", "event": "ev", "count": 90, "reported_on": "2025-11-17", "settles_on": None, "measurement_definition": "Signed review replacing cumulative snapshot."},
        ]
        res = resolve_delivery_outcome(rows, "2025-11-20", "ev")
        self.assertEqual(res["status"], "confirmed")
        self.assertEqual(res["count"], 90)

    def test_adversarial_zero_denominator_and_funnel_only(self) -> None:
        sec = resolve_delivery_secondary(
            [{"report_id": "s1", "metric": "m", "numerator": 0, "denominator": 0, "reported_on": "2026-01-05"}],
            "2026-01-10",
            "m",
        )
        self.assertEqual(sec["status"], "unavailable")

        out = resolve_delivery_outcome(
            [{"report_id": "o1", "stage": "funnel", "event": "outbound_click", "count": 500, "reported_on": "2026-01-05"}],
            "2026-01-10",
            "confirmed_order",
        )
        self.assertEqual(out["status"], "unavailable")

    def test_calculate_marketing_metrics(self) -> None:
        m = calculate_marketing_metrics({
            "spend_usd": 100.0,
            "impressions": 5000,
            "clicks": 200,
            "qualifying_outcomes": 20,
            "secondary_numerator": 1,
            "secondary_denominator": 25,
            "outcome_value_usd": 25.0,
            "incentive_cost_usd": 2.0,
        })
        self.assertEqual(m["cost_per_outcome_usd"], 5.0)
        self.assertEqual(m["net_value_usd"], 360.0)
        self.assertEqual(m["secondary_rate_pct"], 4.0)


class TestCreativeAndMultimodal(unittest.TestCase):
    def test_language_and_timestamp_formatting(self) -> None:
        self.assertEqual(detect_copy_language("ఫ్లిప్‌కార్ట్‌లో కొత్తవారా?"), "te")
        self.assertEqual(detect_copy_language("Check delivery for your PIN code."), "en")
        self.assertEqual(format_timestamp_range(3000, 4000), "00:03–00:04")
        self.assertEqual(format_timestamp_range(4000, 7800), "00:04–00:07.8")

    def test_visual_clearances(self) -> None:
        cr_black = get_creative_details("ad_218")
        an_black = analyze_creative(cr_black)
        res_black = evaluate_creative_clearance(cr_black, an_black, "The black SKU placement is reserved for the all-black shoe shown in the image.")
        self.assertTrue(res_black["cleared"])

        cr_white = get_creative_details("ad_219")
        an_white = analyze_creative(cr_white)
        res_white = evaluate_creative_clearance(cr_white, an_white, "The black SKU placement is reserved for the all-black shoe shown in the image.")
        self.assertFalse(res_white["cleared"])

        cr_jbl = get_creative_details("ad_200")
        an_jbl = analyze_creative(cr_jbl)
        fit_reason = "The fit placement requires a side-on view that makes the position of the blue open-ear clip visible while the wearer is moving."
        seg_front = [{"segment_start_ms": 400, "segment_end_ms": 4400, "playbacks_at_start": 1000, "cta_clicks": 10}]
        seg_side = [{"segment_start_ms": 31700, "segment_end_ms": 35800, "playbacks_at_start": 1000, "cta_clicks": 10}]
        self.assertFalse(evaluate_creative_clearance(cr_jbl, an_jbl, fit_reason, seg_front)["cleared"])
        self.assertTrue(evaluate_creative_clearance(cr_jbl, an_jbl, fit_reason, seg_side)["cleared"])


class TestBudgetAndConstraints(unittest.TestCase):
    def test_budget_validation(self) -> None:
        ok = validate_budget_allocation(
            {"allocations": [{"ad_variant_id": "ad_1", "scope": {"scope_id": "s1"}, "allocation_usd": 60}], "unallocated_budget_usd": 40},
            100.0,
        )
        self.assertTrue(ok["valid"])
        bad = validate_budget_allocation(
            {"allocations": [{"ad_variant_id": "ad_1", "scope": {"scope_id": "s1"}, "allocation_usd": 80}], "unallocated_budget_usd": 40},
            100.0,
        )
        self.assertFalse(bad["valid"])


class TestEndToEndIntegrationAndOutputSchema(unittest.TestCase):
    def test_sample_and_edge_cases(self) -> None:
        store = get_datastore()
        orch = MarketingOrchestrator(RuntimeConfig.from_env(force_no_llm=True))
        for cid in ("case_01", "case_03", "case_12", "case_13", "case_32", "case_33", "case_34", "case_636", "case_50", "case_88", "case_138", "case_426", "case_459"):
            req = store.requests_by_id[cid]
            res = orch.process_request(req)
            self.assertEqual(res["verdict"]["verdict"], "PASS", f"{cid} failed: {res['verdict']['reasons']}")
            if cid in ("case_50", "case_88", "case_138", "case_426", "case_459"):
                props = [c for c in res["plan"]["comparisons"] if c["status"] == "proposed"]
                self.assertTrue(props, f"{cid} missing proposed comparison")
                self.assertIn("fits_budget", props[0])
                self.assertIn("fits_deadline", props[0])

    def test_scored_output_csv_valid(self) -> None:
        if OUTPUT_CSV_PATH.exists():
            with OUTPUT_CSV_PATH.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            if len(rows) > 1:
                check = validate_output_csv(OUTPUT_CSV_PATH, DATASET_DIR / "marketing_requests.csv")
                self.assertTrue(check["valid"], f"output.csv schema check failed: {check['errors']}")
                self.assertEqual(check["row_count"], 500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
