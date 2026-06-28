"""Thin Anthropic SDK wrapper for the generative layer.

Centralises client creation, the web-search tool, and the pause_turn loop so
the previews / news / context modules stay small. Degrades gracefully: if no
ANTHROPIC_API_KEY is set, callers should check `available()` first.
"""
from __future__ import annotations

import json

from .. import config

_WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search"}


def available() -> bool:
    return bool(config.ANTHROPIC_API_KEY)


def read_json_cache(path):
    """Load a cached JSON file, returning None on missing/corrupt content so the
    caller self-heals by re-fetching instead of crashing."""
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError, ValueError):
        return None


def _client():
    import anthropic
    return anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)


def complete(prompt: str, system: str | None = None, *, web_search: bool = False,
             effort: str = "medium", max_tokens: int = 4000) -> str:
    """Single-turn completion. Optionally grounds the answer with web search.

    Returns the concatenated text blocks. Handles the server-tool pause_turn
    loop so multi-round searches finish.
    """
    client = _client()
    tools = [_WEB_SEARCH_TOOL] if web_search else None
    messages = [{"role": "user", "content": prompt}]

    for _ in range(6):  # bound the server-tool continuation loop
        kwargs = dict(
            model=config.LLM_MODEL,
            max_tokens=max_tokens,
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
            messages=messages,
        )
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools
        resp = client.messages.create(**kwargs)
        if resp.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": resp.content})
            continue
        break

    return "".join(b.text for b in resp.content if b.type == "text").strip()


def extract_json(prompt: str, schema: dict, system: str | None = None,
                 *, web_search: bool = False, max_tokens: int = 4000) -> dict:
    """Gather (optionally via web search) then return data validated to `schema`.

    When web_search is on we do it in two steps — search first, then a clean
    structured-output call — because server tools and output_config.format are
    most reliable apart.
    """
    context = ""
    if web_search:
        context = complete(prompt, system=system, web_search=True,
                           effort="medium", max_tokens=max_tokens)
        prompt = (
            f"{prompt}\n\nResearch notes gathered from the web:\n{context}\n\n"
            "Using ONLY the notes above, produce the structured result."
        )

    client = _client()
    kwargs = dict(
        model=config.LLM_MODEL,
        max_tokens=max_tokens,
        thinking={"type": "adaptive"},
        output_config={"effort": "low",
                       "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": prompt}],
    )
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    text = next((b.text for b in resp.content if b.type == "text"), "{}")
    return json.loads(text)
