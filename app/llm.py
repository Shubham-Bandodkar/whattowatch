"""One place that talks to the configured LLM and returns validated JSON.

LLM_PROVIDER=anthropic uses the official Anthropic SDK (Claude, e.g. claude-haiku-5-5).
LLM_PROVIDER=openai_compatible calls an OpenAI-style /chat/completions API (Groq, OpenRouter, ...).
"""
import json

from pydantic import BaseModel

from app import config


def call_json(system: str, user: str, schema: type[BaseModel], max_tokens: int = 4000) -> BaseModel:
    """Ask the LLM for JSON matching `schema`. Raises on any failure; callers decide the fallback."""
    if config.LLM_PROVIDER == "anthropic":
        return _anthropic(system, user, schema, max_tokens)
    if config.LLM_PROVIDER in ("openai", "openai_compatible"):
        return _openai_compatible(system, user, schema)
    raise ValueError(f"Unknown LLM_PROVIDER: {config.LLM_PROVIDER}")


def _anthropic(system: str, user: str, schema: type[BaseModel], max_tokens: int) -> BaseModel:
    import anthropic
    # Uses LLM_API_KEY from .env if set; otherwise the SDK's own lookup
    # (ANTHROPIC_API_KEY or an `ant auth login` profile).
    client = anthropic.Anthropic(api_key=config.LLM_API_KEY or None, timeout=30.0)
    response = client.messages.parse(
        model=config.LLM_MODEL,
        max_tokens=max_tokens,            # room for the model's thinking plus the answer
        output_config={"effort": "low"},  # short, easy tasks: low effort keeps them fast and cheap
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=schema,
    )
    if response.stop_reason != "end_turn" or response.parsed_output is None:
        raise ValueError(f"LLM stopped with {response.stop_reason}")
    return response.parsed_output


def _openai_compatible(system: str, user: str, schema: type[BaseModel]) -> BaseModel:
    import requests
    shape = json.dumps(schema.model_json_schema())
    resp = requests.post(
        f"{config.LLM_BASE_URL.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
        json={"model": config.LLM_MODEL, "response_format": {"type": "json_object"},
              "messages": [{"role": "system", "content": f"{system}\n\nReply with only a JSON object "
                                                         f"matching this JSON schema:\n{shape}"},
                           {"role": "user", "content": user}]},
        timeout=30,
    )
    if not resp.ok:  # include the provider's message, e.g. which model wasn't found
        raise RuntimeError(f"{resp.status_code} from {config.LLM_BASE_URL}: {resp.text[:300]}")
    return schema.model_validate_json(resp.json()["choices"][0]["message"]["content"])
