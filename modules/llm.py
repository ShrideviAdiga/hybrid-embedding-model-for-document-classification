"""
llm.py — a single, provider-agnostic entry point for calling an LLM.

Tries whichever API key is configured in the environment / .env file,
in this order: Anthropic Claude → OpenAI → Grok (xAI). None of these
are required — every caller in this project treats `generate()` as
optional and falls back to a fully offline path if it raises.

Grok (xAI) exposes an OpenAI-compatible API, so it reuses the `openai`
client pointed at a different base_url — no extra SDK needed.
"""
from __future__ import annotations

from config import ANTHROPIC_API_KEY, OPENAI_API_KEY, GROK_API_KEY, GROK_MODEL


def is_available() -> bool:
    return bool(ANTHROPIC_API_KEY or OPENAI_API_KEY or GROK_API_KEY)


def active_provider() -> str:
    if ANTHROPIC_API_KEY:
        return "anthropic"
    if OPENAI_API_KEY:
        return "openai"
    if GROK_API_KEY:
        return "grok"
    return "none"


def generate(prompt: str, max_tokens: int = 700) -> str:
    provider = active_provider()
    if provider == "anthropic":
        return _anthropic(prompt, max_tokens)
    if provider == "openai":
        return _openai(prompt, max_tokens)
    if provider == "grok":
        return _grok(prompt, max_tokens)
    raise RuntimeError(
        "No LLM API key configured — set ANTHROPIC_API_KEY, OPENAI_API_KEY, "
        "or GROK_API_KEY in your .env file to enable this."
    )


def _anthropic(prompt: str, max_tokens: int) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()


def _openai(prompt: str, max_tokens: int) -> str:
    import openai
    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


def _grok(prompt: str, max_tokens: int) -> str:
    import openai  # Grok speaks the OpenAI chat-completions protocol
    client = openai.OpenAI(api_key=GROK_API_KEY, base_url="https://api.x.ai/v1")
    resp = client.chat.completions.create(
        model=GROK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()
