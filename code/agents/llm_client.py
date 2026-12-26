"""Unified LLM/VLM client wrapper with token usage and cost tracking."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from code.config.settings import MODEL_PRICING_PER_1M, RuntimeConfig


@dataclass
class ModelUsageStats:
    """Tracks call counts, tokens, and estimated USD cost for a model."""

    provider: str
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def estimated_cost_usd(self) -> float:
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(self.model, (0.0, 0.0))
        return (self.input_tokens / 1_000_000.0) * in_rate + (self.output_tokens / 1_000_000.0) * out_rate


@dataclass
class UsageLedger:
    """Aggregates model usage across an entire run."""

    by_model: dict[tuple[str, str], ModelUsageStats] = field(default_factory=dict)

    def record(self, provider: str, model: str, input_tokens: int, output_tokens: int) -> None:
        key = (provider, model)
        if key not in self.by_model:
            self.by_model[key] = ModelUsageStats(provider=provider, model=model)
        st = self.by_model[key]
        st.calls += 1
        st.input_tokens += int(input_tokens)
        st.output_tokens += int(output_tokens)

    def summary(self, num_requests: int) -> dict[str, Any]:
        models = []
        total_calls = 0
        total_in = 0
        total_out = 0
        total_cost = 0.0
        for st in self.by_model.values():
            total_calls += st.calls
            total_in += st.input_tokens
            total_out += st.output_tokens
            total_cost += st.estimated_cost_usd
            models.append({
                "provider": st.provider,
                "model": st.model,
                "calls": st.calls,
                "input_tokens": st.input_tokens,
                "output_tokens": st.output_tokens,
                "total_tokens": st.total_tokens,
                "estimated_cost_usd": round(st.estimated_cost_usd, 6),
            })
        denom = max(1, num_requests)
        total_tokens = total_in + total_out
        return {
            "num_requests": num_requests,
            "models": models,
            "total_calls": total_calls,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_tokens,
            "avg_tokens_per_request": round(total_tokens / denom, 2),
            "estimated_total_cost_usd": round(total_cost, 6),
            "estimated_cost_per_request_usd": round(total_cost / denom, 6),
        }


class LLMClient:
    """Provider-agnostic LLM client with deterministic fallback when no API key is configured."""

    def __init__(self, config: RuntimeConfig, ledger: UsageLedger | None = None) -> None:
        self.config = config
        self.ledger = ledger or UsageLedger()

    def generate_json(self, system_prompt: str, user_prompt: str, max_tokens: int = 800) -> dict[str, Any] | None:
        """Call the configured LLM for structured JSON synthesis; returns None if disabled or on error."""
        if not self.config.use_llm:
            return None
        try:
            import httpx

            if self.config.llm_provider == "gemini" and self.config.gemini_api_key:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.config.llm_model}:generateContent"
                payload = {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"parts": [{"text": user_prompt}]}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "temperature": 0.1,
                        "maxOutputTokens": max_tokens,
                    },
                }
                resp = httpx.post(url, params={"key": self.config.gemini_api_key}, json=payload, timeout=45.0)
                resp.raise_for_status()
                data = resp.json()
                meta = data.get("usageMetadata", {})
                self.ledger.record(
                    "gemini",
                    self.config.llm_model,
                    meta.get("promptTokenCount", 0),
                    meta.get("candidatesTokenCount", 0),
                )
                txt = data["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(txt)

            if self.config.llm_provider == "openai":
                base = (self.config.openai_base_url or "https://api.openai.com/v1").rstrip("/")
                headers = {"Content-Type": "application/json"}
                if self.config.openai_api_key:
                    headers["Authorization"] = f"Bearer {self.config.openai_api_key}"
                payload = {
                    "model": self.config.llm_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.1,
                    "max_tokens": max_tokens,
                }
                resp = httpx.post(f"{base}/chat/completions", headers=headers, json=payload, timeout=45.0)
                resp.raise_for_status()
                data = resp.json()
                usage = data.get("usage", {})
                self.ledger.record(
                    "openai",
                    self.config.llm_model,
                    usage.get("prompt_tokens", 0),
                    usage.get("completion_tokens", 0),
                )
                txt = data["choices"][0]["message"]["content"]
                return json.loads(txt)

            if self.config.llm_provider == "anthropic" and self.config.anthropic_api_key:
                headers = {
                    "x-api-key": self.config.anthropic_api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }
                payload = {
                    "model": self.config.llm_model,
                    "max_tokens": max_tokens,
                    "temperature": 0.1,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                }
                resp = httpx.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=45.0)
                resp.raise_for_status()
                data = resp.json()
                usage = data.get("usage", {})
                self.ledger.record(
                    "anthropic",
                    self.config.llm_model,
                    usage.get("input_tokens", 0),
                    usage.get("output_tokens", 0),
                )
                txt = data["content"][0]["text"]
                return json.loads(txt)
        except Exception:
            return None
        return None
