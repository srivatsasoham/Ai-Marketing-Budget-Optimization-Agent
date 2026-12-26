# AI Marketing Budget Optimization Agent — Solution Guide

## Architecture Overview

The solution in `code/` implements a modular, multi-agent marketing optimization and independent evaluation pipeline across 30 client campaigns:

1. **Client Brief Retrieval Agent (`agents/brief_agent.py`)**: Parses campaign briefs (`dataset/campaign_briefs/*.md`), request objectives (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`), fixed budgets, protected secondary metric limits (`<=` / `>=`), eligible scopes, and request directives.
2. **Performance Analysis Agent (`agents/performance_agent.py`, `tools/metrics.py`)**: Enforces `reported_on <= as_of` and `effective_on <= as_of` temporal cutoffs, selects the latest reconciled snapshot per delivery, pools multi-delivery slices per `(ad_id, scope_id)`, classifies metric statuses (`confirmed`, `pending`, `unavailable`, `partial_window`), and computes secondary-limit cushions and single-event sensitivity shifts.
3. **Creative Intelligence Agent (`agents/creative_agent.py`, `tools/creative_analysis.py`)**: Inspects ad copy, CTAs, Unicode language scripts, video segment CTA engagement (`video_segment_metrics.sqlite`), and visual image/video assets (`dataset/media/`), evaluating active placement clearances against `ad_limits.sqlite`.
4. **Experiment Recommendation Agent (`agents/experiment_agent.py`)**: Audits completed `ab_tests.sqlite` comparisons (filtering by `reported_on <= as_of`, separating valid pooled assignments from confounded/audience-expansion refills, and flagging multi-element confounds) and designs proposed follow-up A/B tests with `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` checks.
5. **Marketing Decision Agent & Constrained Optimizer (`agents/decision_agent.py`, `optimization/budget_optimizer.py`)**: Solves fractional cap-constrained allocations, indivisible block bookings, and mutually exclusive full-budget contribution alternatives while leaving unsupported budget unallocated.
6. **Independent Evaluation Agent (`agents/evaluation_agent.py`, `evaluation/main.py`)**: Verifies budget reconciliation, scope/ad caps, eligibility, secondary metric limits, `as_of` cutoff compliance, citation validity, and `output.csv` schema compliance.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r code/requirements.txt
```

Optional LLM/VLM configuration: copy `code/.env.example` to `.env` (or export `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`). If no API key is set, the system runs in deterministic local mode using cached multimodal visual observations in `code/cache/media_vision_cache.json` and reports 0 external API calls in `evaluation/usage_report.md`.

## Reproduce `output.csv` and Evaluation

Run from the repository root:

```bash
python3 code/main.py
```

This generates `output.csv` at the repository root, `code/evaluation/traces/scored_traces.jsonl`, and `code/evaluation/usage_report.md`.

Run the independent evaluator and automated test suite:

```bash
python3 code/evaluation/main.py
python3 code/evaluation/tests/test_suite.py
```

To validate against the 37 worked sample cases:

```bash
python3 code/main.py --sample
python3 code/evaluation/main.py --sample
```

## Comparisons, Evaluation, and Reproducibility

- **Comparisons**: Completed `ab_tests` are audited at `as_of`. Refill deliveries marked with audience expansion or non-deduplicated repeat-shopper lists are excluded from pooled arm metrics; multi-element changes prevent attributing lift to a single element. Proposed tests compare `estimated_cost_usd` against post-rollout `unallocated_budget_usd` and verify sample/delivery/review calendar feasibility against `decision_deadline`.
- **Evaluator**: `code/evaluation/main.py` independently re-reads the SQLite/CSV datasets, checks every row's budget reconciliation, caps, eligibility, secondary limits, `as_of` cutoff isolation, source IDs, and schema, emitting `code/evaluation/evaluation.md` and `code/evaluation/evaluation_report.json`.
- **Reproducibility & Model Costs**: In deterministic local mode (`--no-llm` or no API key), runs are 100% reproducible with `$0.00` API cost. When an external LLM/VLM key is configured, `temperature=0.1` is used for rationale polishing and uncached image inspection, and exact token/cost totals are logged in `code/evaluation/usage_report.md`.
