"""Central configuration for paths, LLM providers, pricing, and caching."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"
MEDIA_DIR = DATASET_DIR / "media"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
CACHE_DIR = CODE_ROOT / "cache"
OUTPUT_CSV_PATH = REPO_ROOT / "output.csv"
EVALUATION_DIR = CODE_ROOT / "evaluation"
EVALUATION_MD_PATH = EVALUATION_DIR / "evaluation.md"
USAGE_REPORT_MD_PATH = EVALUATION_DIR / "usage_report.md"

SQLITE_FILES = {
    "ads": DATASET_DIR / "ads.sqlite",
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "local-deterministic-engine": (0.0, 0.0),
}


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime settings loaded from environment variables."""

    llm_provider: str
    llm_model: str
    vlm_model: str
    use_llm: bool
    use_vlm: bool
    openai_api_key: str | None
    openai_base_url: str | None
    gemini_api_key: str | None
    anthropic_api_key: str | None
    cache_enabled: bool = True

    @classmethod
    def from_env(cls, force_no_llm: bool = False) -> "RuntimeConfig":
        openai_key = os.getenv("OPENAI_API_KEY") or None
        openai_base = os.getenv("OPENAI_BASE_URL") or None
        gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
        anthropic_key = os.getenv("ANTHROPIC_API_KEY") or None

        if force_no_llm:
            return cls(
                llm_provider="local",
                llm_model="local-deterministic-engine",
                vlm_model="local-multimodal-cache",
                use_llm=False,
                use_vlm=False,
                openai_api_key=None,
                openai_base_url=None,
                gemini_api_key=None,
                anthropic_api_key=None,
            )

        if gemini_key:
            provider = "gemini"
            model = os.getenv("LLM_MODEL", "gemini-2.5-flash")
            vlm = os.getenv("VLM_MODEL", "gemini-2.5-flash")
            use_llm = True
            use_vlm = True
        elif openai_key or openai_base:
            provider = "openai"
            model = os.getenv("LLM_MODEL", "gpt-4o-mini")
            vlm = os.getenv("VLM_MODEL", "gpt-4o-mini")
            use_llm = True
            use_vlm = bool(openai_key)
        elif anthropic_key:
            provider = "anthropic"
            model = os.getenv("LLM_MODEL", "claude-3-5-haiku-latest")
            vlm = os.getenv("VLM_MODEL", "claude-3-5-haiku-latest")
            use_llm = True
            use_vlm = True
        else:
            provider = "local"
            model = "local-deterministic-engine"
            vlm = "local-multimodal-cache"
            use_llm = False
            use_vlm = False

        return cls(
            llm_provider=provider,
            llm_model=model,
            vlm_model=vlm,
            use_llm=use_llm,
            use_vlm=use_vlm,
            openai_api_key=openai_key,
            openai_base_url=openai_base,
            gemini_api_key=gemini_key,
            anthropic_api_key=anthropic_key,
        )
