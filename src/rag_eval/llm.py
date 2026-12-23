"""Text completion adapters. Only explicitly selected HTTP clients contact a server."""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import quote

import httpx

from .retrieval.bm25 import tokenize


class LLMClient(Protocol):
    def complete(self, system: str, prompt: str) -> str:
        """Return the model's JSON text without interpreting its citations."""
        ...


@dataclass
class FakeLLMClient:
    response: str
    calls: list[tuple[str, str]] = field(default_factory=list, init=False)

    def complete(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        return self.response


class ExtractiveClient:
    """Offline preview that quotes a matching passage verbatim."""

    def complete(self, system: str, prompt: str) -> str:
        data = json.loads(prompt)
        terms = set(tokenize(" ".join([data["question"], *data["apis"]]))) - {
            "a", "an", "are", "can", "do", "does", "how", "i", "in", "is", "of",
            "on", "the", "to", "what", "which", "with", "use", "for", "and", "it",
        }
        terms.discard(data["version"])
        terms.difference_update(item["corpus"].casefold() for item in data["context"].values())
        best = 0
        result: dict[str, object] = {
            "abstained": True, "refusal_reason": "No matching passage.", "answer": "",
            "citations": [],
        }
        for marker, item in data["context"].items():
            for line in re.split(r"\n|(?<=[.!?])\s+", item["content"]):
                score = len(terms.intersection(tokenize(line)))
                if score > best:
                    best = score
                    result = {
                        "abstained": False,
                        "refusal_reason": None,
                        "answer": f"{line.strip()} {marker}",
                        "citations": [{"marker": marker, "quote": line.strip()}],
                    }
        return json.dumps(result)


@dataclass
class OpenAICompatibleClient:
    """Chat Completions client for a hosted or local OpenAI-compatible endpoint."""

    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = field(default=None, repr=False)

    def complete(self, system: str, prompt: str) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = httpx.post(
            f"{self.base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=60,
        )
        response.raise_for_status()
        choices = response.json().get("choices")
        if not choices:
            return ""
        return choices[0].get("message", {}).get("content") or ""


@dataclass
class GeminiClient:
    model: str
    api_key: str = field(repr=False)

    def complete(self, system: str, prompt: str) -> str:
        model = quote(self.model.removeprefix("models/"), safe="")
        response = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": self.api_key},
            json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
            },
            timeout=60,
        )
        response.raise_for_status()
        candidates = response.json().get("candidates")
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(part.get("text", "") for part in parts if not part.get("thought"))


def make_client(provider: str, model: str | None, base_url: str | None) -> LLMClient:
    if provider == "extractive":
        return ExtractiveClient()
    if not model:
        raise ValueError(f"A model ID is required for {provider}")
    if provider == "local":
        return OpenAICompatibleClient(model, base_url or "http://127.0.0.1:8000/v1")
    if provider == "gemini":
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("Set GEMINI_API_KEY to use Gemini")
        return GeminiClient(model, key)
    if provider != "openai":
        raise ValueError(f"Unknown provider {provider}")
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY to use the OpenAI-compatible provider")
    return OpenAICompatibleClient(model, base_url or "https://api.openai.com/v1", key)
