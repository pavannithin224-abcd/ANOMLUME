"""LLM provider configuration: get/set, client selection, key never leaked. No network."""

from __future__ import annotations

import backend.api.services as svc
from backend.llm.investigation import AnthropicClient, OllamaClient, OpenAIClient


def test_provider_config_and_client_selection(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(svc, "_LLM_CONFIG", tmp_path / "llm_config.json")
    s = svc.RealServices()

    # default: no provider -> abstain, health llm false
    assert s.get_llm_config()["provider"] == "none"
    assert s._build_client() is None
    assert s.health()["llm"] is False

    # ollama: local, no key
    s.set_llm_config("ollama", model="qwen2.5:1.5b", endpoint="http://localhost:11434")
    cfg = s.get_llm_config()
    assert cfg["provider"] == "ollama"
    assert cfg["has_key"] is False
    assert isinstance(s._build_client(), OllamaClient)
    assert s.health()["llm"] is True

    # anthropic: key stored but never returned
    s.set_llm_config("anthropic", api_key="sk-secret-123")
    cfg = s.get_llm_config()
    assert cfg["provider"] == "anthropic"
    assert cfg["has_key"] is True
    assert "sk-secret-123" not in str(cfg)
    assert isinstance(s._build_client(), AnthropicClient)

    # blank key on a later save keeps the existing key
    s.set_llm_config("anthropic", model="claude-haiku-4-5", api_key="")
    assert s.get_llm_config()["has_key"] is True

    # openai
    s.set_llm_config("openai", api_key="sk-oai-9")
    assert isinstance(s._build_client(), OpenAIClient)

    # back to none
    s.set_llm_config("none")
    assert s._build_client() is None
    assert s.health()["llm"] is False
