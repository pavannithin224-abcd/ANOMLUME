"""Local LLM incident investigation over an EvidenceBundle, with mandatory citation verification.

The LLM only explains; the deterministic verifier decides what survives. Flow:
  build_messages(bundle) -> client.chat(json) -> parse_answer() -> verify_answer() -> VerifiedAnswer.
The Ollama client talks to the local HTTP API via stdlib urllib (no extra dependency). If Ollama is
not running, investigate() raises OllamaUnavailable — detection and retrieval are unaffected.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Protocol

from backend.llm.citation import Answer, Citation, Claim, VerifiedAnswer, verify_answer
from backend.llm.evidence import EvidenceBundle
from backend.llm.prompts import build_messages


class LLMUnavailable(RuntimeError):
    pass


# Backward-compatible alias (Ollama was the first client).
OllamaUnavailable = LLMUnavailable


class ChatClient(Protocol):
    def chat(self, messages: list[dict]) -> str: ...


class OllamaClient:
    def __init__(
        self,
        model: str = "qwen2.5:1.5b-instruct",
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def chat(self, messages: list[dict]) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.0, "seed": 42},
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise OllamaUnavailable(str(e)) from e
        return body.get("message", {}).get("content", "")


class LlamaCppClient:
    """In-process llama.cpp client over a local GGUF file (no server, no extra runtime)."""

    def __init__(
        self, model_path: str, n_ctx: int = 4096, seed: int = 42, n_threads: int | None = None
    ) -> None:
        from llama_cpp import Llama  # lazy, optional dependency

        self._llm = Llama(
            model_path=model_path, n_ctx=n_ctx, seed=seed, n_threads=n_threads, verbose=False
        )

    def chat(self, messages: list[dict]) -> str:
        out = self._llm.create_chat_completion(
            messages=messages,
            temperature=0.0,
            seed=42,
            response_format={"type": "json_object"},
        )
        return out["choices"][0]["message"]["content"]


class AnthropicClient:
    """Anthropic Messages API via stdlib urllib. Explanations only; the verifier still gates output."""

    def __init__(self, api_key: str, model: str = "claude-haiku-4-5", timeout: float = 60.0) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def chat(self, messages: list[dict]) -> str:
        system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
        turns = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") in ("user", "assistant")
        ]
        payload = json.dumps(
            {
                "model": self.model,
                "max_tokens": 1024,
                "temperature": 0.0,
                "system": system
                + "\n\nRespond with a single JSON object only, no prose outside it.",
                "messages": turns,
            }
        ).encode()
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={
                "content-type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise LLMUnavailable(str(e)) from e
        parts = body.get("content", [])
        return parts[0].get("text", "") if parts else ""


class OpenAIClient:
    """OpenAI Chat Completions API via stdlib urllib (JSON mode). Explanations only."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", timeout: float = 60.0) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def chat(self, messages: list[dict]) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
            }
        ).encode()
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise LLMUnavailable(str(e)) from e
        choices = body.get("choices", [])
        return choices[0].get("message", {}).get("content", "") if choices else ""



def parse_answer(raw: str) -> Answer:
    """Parse model JSON into an Answer; any malformation yields an empty (abstaining) answer."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return Answer(claims=[])
    claims = []
    for c in data.get("claims", []) if isinstance(data, dict) else []:
        if not isinstance(c, dict):
            continue
        cits = [
            Citation(str(x.get("chunk_id", "")), str(x.get("quote", "")))
            for x in c.get("citations", [])
            if isinstance(x, dict)
        ]
        claims.append(Claim(str(c.get("text", "")), cits))
    return Answer(claims=claims)


def investigate(
    bundle: EvidenceBundle, client: ChatClient, min_relevance: float = 0.0
) -> VerifiedAnswer:
    # deterministic relevance gate: if the best retrieved passage is too weak (off-domain),
    # abstain WITHOUT calling the LLM. The verifier checks that a quote is real; this checks it
    # is relevant. Threshold 0.71 cleanly separates on- vs off-domain on the bge-small KB.
    if bundle.top_relevance is not None and bundle.top_relevance < min_relevance:
        return VerifiedAnswer(claims=[], abstained=True, rejected_citations=0)
    raw = client.chat(build_messages(bundle))
    return verify_answer(parse_answer(raw), bundle)
