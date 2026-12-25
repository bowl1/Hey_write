"""DeepSeek calls: chat with tools, built-in web search, and embeddings."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

BASE_URL = "https://api.deepseek.com"


class ModelError(RuntimeError):
    """The model service failed. The message is safe to show to users."""


class DeepSeek:
    def __init__(self):
        self.key = os.getenv("DEEPSEEK_API_KEY", "")
        if not self.key:
            raise ModelError("The AI service is not configured.")
        self.model = os.getenv("DOCFILL_MODEL", "deepseek-flash")
        self.client = httpx.Client(timeout=httpx.Timeout(180, connect=15))

    def _post(self, path: str, body: dict, headers: dict) -> dict:
        try:
            response = self.client.post(BASE_URL + path, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise ModelError("The AI service could not be reached.") from exc
        if response.status_code in {401, 403}:
            raise ModelError("The AI service rejected its API key.")
        if response.status_code == 402:
            raise ModelError("The AI service account has no balance left.")
        if response.status_code == 429:
            raise ModelError("The AI service is busy. Please try again shortly.")
        if response.status_code != 200:
            raise ModelError(f"The AI service returned an error ({response.status_code}).")
        try:
            return response.json()
        except ValueError as exc:
            raise ModelError("The AI service returned an unreadable reply.") from exc

    def chat(self, messages: list[dict], tools: list[dict], force: str | None = None) -> dict:
        body: dict[str, Any] = {
            "model": self.model, "messages": messages, "tools": tools, "temperature": 0,
            "max_tokens": 8000, "thinking": {"type": "disabled"},
        }
        if force:
            body["tool_choice"] = {"type": "function", "function": {"name": force}}
        data = self._post("/chat/completions", body, {"Authorization": f"Bearer {self.key}"})
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError) as exc:
            raise ModelError("The AI service returned an empty reply.") from exc
        return {key: message[key] for key in ("role", "content", "tool_calls") if message.get(key) is not None}

    def web_search(self, question: str) -> dict:
        """Let the model search on its own. Returns its answer and the pages it saw."""
        data = self._post("/anthropic/v1/messages", {
            "model": self.model, "max_tokens": 1500, "thinking": {"type": "disabled"},
            "tools": [{"type": "deepseek_web_search", "name": "deepseek_web_search"}],
            "messages": [{"role": "user", "content": question}],
        }, {"x-api-key": self.key})
        cited, seen, answer = [], [], ""
        for block in data.get("content", []):
            if block.get("type") == "text":
                answer += block.get("text", "")
                cited += [c["url"] for c in block.get("citations") or [] if c.get("url")]
            elif block.get("type") == "web_search_tool_result":
                seen += [r["url"] for r in block.get("content") or [] if r.get("url")]
        return {"answer": answer.strip(), "urls": list(dict.fromkeys(cited + seen))}


def call_arguments(call: dict) -> dict:
    try:
        value = json.loads(call["function"]["arguments"] or "{}")
    except (KeyError, TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def embed_texts(texts: list[str]) -> list[list[float]]:
    """OpenAI embeddings. The caller falls back to keyword search when this fails."""
    vectors: list[list[float]] = []
    with httpx.Client(timeout=30, headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}) as client:
        for start in range(0, len(texts), 500):
            response = client.post("https://api.openai.com/v1/embeddings", json={
                "model": "text-embedding-3-small", "input": [text[:8000] or " " for text in texts[start:start + 500]]})
            response.raise_for_status()
            vectors += [item["embedding"] for item in sorted(response.json()["data"], key=lambda item: item["index"])]
    return vectors
