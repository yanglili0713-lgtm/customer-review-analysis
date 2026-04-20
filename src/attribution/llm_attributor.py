from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI


ALLOWED_CATEGORIES = {
    "service",
    "product_quality",
    "price",
    "environment",
    "waiting_time",
    "other_negative",
}


def heuristic_attribute(review_text: str) -> dict[str, Any]:
    text = review_text.lower()

    rules = {
        "waiting_time": ["wait", "waiting", "forever", "slow", "long line", "queue", "late"],
        "service": ["rude", "staff", "waiter", "cashier", "manager", "service", "ignored", "attitude"],
        "price": ["expensive", "price", "overpriced", "cost", "too much"],
        "product_quality": ["cold", "stale", "broken", "quality", "defective", "bad taste", "spoiled"],
        "environment": ["dirty", "noisy", "crowded", "smell", "environment", "messy", "unclean"],
    }

    for category, keywords in rules.items():
        for kw in keywords:
            if kw in text:
                return {
                    "category": category,
                    "reason": f"Matched keyword: {kw}",
                    "source": "heuristic_fallback",
                }

    return {
        "category": "other_negative",
        "reason": "No strong keyword matched.",
        "source": "heuristic_fallback",
    }


class LLMAttributor:
    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")

        self.client = None
        self.available = False

        if self.api_key:
            try:
                if self.base_url:
                    self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
                else:
                    self.client = OpenAI(api_key=self.api_key)
                self.available = True
            except Exception:
                self.client = None
                self.available = False

    def _build_messages(self, review_text: str) -> list[dict[str, str]]:
        system_prompt = """
You are a strict review issue attribution assistant.

Your task:
Classify a negative customer review into exactly one category from:
[service, product_quality, price, environment, waiting_time, other_negative]

Output strict JSON only:
{
  "category": "...",
  "reason": "short evidence phrase from the review"
}

Examples:
Review: The waiter ignored us for twenty minutes and was rude.
Output: {"category":"service","reason":"ignored us, rude"}

Review: I waited forever for my order.
Output: {"category":"waiting_time","reason":"waited forever"}

Review: Too expensive for such a small portion.
Output: {"category":"price","reason":"too expensive"}
""".strip()

        user_prompt = f"Review: {review_text}"
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _safe_parse_json(self, text: str) -> dict[str, Any] | None:
        text = text.strip()
        try:
            return json.loads(text)
        except Exception:
            pass

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                return None
        return None

    def attribute(self, review_text: str) -> dict[str, Any]:
        if not self.available:
            return heuristic_attribute(review_text)

        try:
            response = self.client.responses.create(
                model=self.model_name,
                input=self._build_messages(review_text),
            )

            # 尽量兼容不同响应对象
            output_text = ""
            if hasattr(response, "output_text"):
                output_text = response.output_text or ""
            else:
                output_text = str(response)

            parsed = self._safe_parse_json(output_text)
            if not parsed:
                return heuristic_attribute(review_text)

            category = str(parsed.get("category", "")).strip()
            reason = str(parsed.get("reason", "")).strip()

            if category not in ALLOWED_CATEGORIES:
                return heuristic_attribute(review_text)

            return {
                "category": category,
                "reason": reason or "LLM returned empty reason.",
                "source": "llm",
            }

        except Exception:
            return heuristic_attribute(review_text)