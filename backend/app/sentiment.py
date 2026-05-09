from __future__ import annotations

import json
from typing import Literal

import httpx

from .config import settings


def _keyword_sentiment(text: str) -> tuple[str, float, str]:
    t = text.lower()
    pos_words = ["surge", "rally", "beat", "growth", "bullish", "strong"]
    neg_words = ["crash", "drop", "miss", "recession", "bearish", "weak"]

    pos = sum(1 for w in pos_words if w in t)
    neg = sum(1 for w in neg_words if w in t)
    raw = (pos - neg) / max(1, pos + neg)
    score = max(-1.0, min(1.0, raw))
    label = "positive" if score > 0.15 else "negative" if score < -0.15 else "neutral"
    return label, float(score), "keyword"


async def _openai_sentiment(text: str) -> tuple[str, float, str]:
    if not settings.openai_api_key:
        return _keyword_sentiment(text)

    prompt = (
        "Classify financial sentiment of this news text as positive/neutral/negative and "
        "return JSON with keys: label, score where score is in [-1,1]. Text: "
        f"{text}"
    )

    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.openai_model,
        "messages": [
            {"role": "system", "content": "You are a precise financial sentiment classifier."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }

    url = "https://api.openai.com/v1/chat/completions"
    try:
        async with httpx.AsyncClient(timeout=12) as client:
            res = await client.post(url, headers=headers, json=payload)
            res.raise_for_status()
            content = res.json()["choices"][0]["message"]["content"]
            data = json.loads(content)
            label = str(data.get("label", "neutral")).lower()
            score = float(data.get("score", 0.0))
            score = max(-1.0, min(1.0, score))
            if label not in {"positive", "neutral", "negative"}:
                label = "neutral"
            return label, score, "openai"
    except Exception:
        return _keyword_sentiment(text)


async def analyze_sentiment(text: str) -> tuple[str, float, str]:
    provider: Literal["openai", "keyword"] = "openai" if settings.llm_provider == "openai" else "keyword"
    if provider == "openai":
        return await _openai_sentiment(text)
    return _keyword_sentiment(text)

