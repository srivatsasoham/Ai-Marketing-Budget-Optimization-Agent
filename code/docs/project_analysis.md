# Project Dataset & Schema Analysis

## 1. Repository & Challenge Overview
- **Task**: Recommend budget allocations across 30 client campaigns (`campaign_01` through `campaign_30`) for 500 scored requests in `dataset/marketing_requests.csv` (validated against 37 worked sample cases in `dataset/sample_marketing_requests.csv` and `dataset/sample_output.csv`).
- **Required Output (`output.csv`)**: Exact column order:
  1. `case_id`
  2. `allocations_json` (JSON array of `{"ad_variant_id": ..., "scope": {"scope_id": ...}, "allocation_usd": ...}`)
  3. `unallocated_budget_usd` (numeric USD remaining from `budget_usd` after rollout allocations)
  4. `decision_metrics_json` (JSON array of primary & secondary metric objects per evaluated `(ad_variant_id, scope_id)`)
  5. `creative_recommendations_json` (JSON array of creative edit/keep/new-brief objects)
  6. `comparisons_json` (JSON array of `analyzed` completed A/B tests and `proposed` follow-up A/B test designs)
  7. `evidence_refs_json` (JSON array of `{"source_id": ..., "detail": ...}`)
  8. `rationale` (concise plain-text summary tying objective, constraints, evidence, and recommendations together)
- **Formatting Rules**: UTF-8, LF line endings, compact single-line JSON in `_json` cells, `[]` for empty lists, JSON `null` for pending/unavailable values, numeric `0` for measured zeros.

## 2. Input Datasets & Entity Relationships

```
marketing_requests.csv (500 scored rows; sample_marketing_requests.csv: 37 rows)
  ├── campaign_id ──▶ dataset/campaign_briefs/*.md (30 markdown briefs)
  ├── case_id     ──▶ case_scopes.sqlite (1,239 rows; 45 peer scopes have case_id IS NULL)
  │                     ├── scope_id ──▶ ad_limits.sqlite (792 rows)
  │                     └── scope_id ──▶ delivery_report.sqlite (2,155 rows)
  │                                        ├── ad_id       ──▶ ads.sqlite (221 rows: 207 campaign, 14 peer)
  │                                        │                    └── media_path ──▶ dataset/media/ (60 .jpg, 28 .mp4)
  │                                        ├── delivery_id ──▶ outcome_reports.sqlite (4,571 rows)
  │                                        ├── delivery_id ──▶ secondary_reports.sqlite (2,193 rows)
  │                                        ├── delivery_id ──▶ ab_tests.sqlite (210 rows, 98 comparison_ids)
  │                                        └── delivery_id ──▶ video_segment_metrics.sqlite (594 rows, 270 deliveries)
```

## 3. Critical Analytical & Temporal Rules Observed in the Data

1. **Temporal Cutoff (`as_of`)**:
   - All `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`, and `ad_limits` MUST be filtered to `reported_on <= as_of` (and `effective_on <= as_of` for `ad_limits`).
   - Multiple reports for the same `(delivery_id, event)` or `(delivery_id, metric)` represent reconciled updates over time; use the **latest** valid report as of `as_of`, never sum across snapshots.
   - Distinct `delivery_id`s for the same `(scope_id, ad_id)` represent separate delivery slices and are pooled (`spend_usd`, `qualifying_outcomes`, secondary `numerator` and `denominator`).
2. **Statuses in `decision_metrics_json`**:
   - `confirmed`: Settled count/rate available at `as_of`.
   - `pending`: Report has `count IS NULL` or `numerator IS NULL` with `settles_on > as_of` (or `settles_on` pending review).
   - `unavailable`: No outcome/secondary report exists by `as_of` (e.g., funnel-only `outbound_click` reference extracts) or denominator is 0.
   - `partial_window`: Report `measurement_definition` indicates an incomplete/partial window.
   - `projected`: Forecasted outcome count (e.g., indivisible block / full-budget reservation comparisons).
3. **Objectives (`marketing_requests.objective`)**:
   - `cost_per_outcome` (418/500): Minimize `spend_usd / qualifying_outcomes`.
   - `max_confirmed_outcomes` (30/500): Maximize confirmed qualifying outcomes (or projected whole outcomes for mutually exclusive indivisible blocks).
   - `net_value` (52/500): Maximize `qualifying_outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd`.
4. **Secondary Metric Protection**:
   - Supports both `<=` and `>=`. If `secondary.status != 'confirmed'` or `meets_limit != True`, the placement cannot be funded.
5. **Eligibility, Caps & Indivisible Bookings**:
   - Bookable only if `eligible == 1` and effective `max_spend_usd > 0`, `remaining_capacity != 0`, and creative clearance passes.
6. **Creative Clearances, Multimodal Assets & A/B Tests**:
   - `ad_limits.reason` enforces visual/copy/CTA/video-segment requirements verified via multimodal inspection.
   - `ab_tests` are audited for `reported_on <= as_of`, confounded/audience-expansion refills, and multi-element changes.
   - Proposed A/B tests check `estimated_cost_usd` vs `available_for_test_usd = unallocated_budget_usd` (`fits_budget`) and delivery+review calendar math against `decision_deadline` (`fits_deadline`).
