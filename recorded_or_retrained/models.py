"""The models and the settings each was run with. Built-in thinking is off wherever the provider allows it."""
from __future__ import annotations

from dataclasses import dataclass, field

# provider: (SDK, base URL, environment variable with the key)
PROVIDERS = {
    "openai": ("openai", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "anthropic": ("anthropic", "https://api.anthropic.com", "ANTHROPIC_API_KEY"),
    "openrouter": ("openai", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "deepseek": ("openai", "https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "tensormesh": ("openai", "https://serverless.tensormesh.ai/v1", "TENSORMESH_API_KEY"),
    "vllm": ("openai", "http://localhost:8000/v1", "VLLM_API_KEY"),  # override the URL with VLLM_BASE_URL
}


@dataclass(frozen=True)
class Model:
    id: str            # the model string sent to the provider
    name: str          # the name in the paper
    provider: str
    sampling: str      # "greedy" (temperature 0), "reasoning" (OpenAI reasoning models) or "default" (Anthropic)
    extra: dict = field(default_factory=dict)


_LOW = {"output_config": {"effort": "low"}}
_THINKING_OFF = {"top_k": 40, "chat_template_kwargs": {"enable_thinking": False}}
_THINKING_OFF_QWEN = {"top_k": 40, "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}


def _pinned(host: str, **extra) -> dict:
    """One OpenRouter host and no fallbacks, so that a run comes from one served copy."""
    return {"provider": {"order": [host], "allow_fallbacks": False}, **extra}


CURRENT = (
    Model("claude-haiku-5-5", "Claude Haiku 5.5", "anthropic", "default", {"thinking": {"type": "disabled"}, **_LOW}),
    Model("claude-sonnet-5-5", "Claude Sonnet 5.5", "anthropic", "default",
          {"thinking": {"type": "between_tools"}, **_LOW}),
    Model("gpt-6-luna", "gpt-6-luna", "openai", "reasoning", {"reasoning_effort": "none"}),
    Model("gpt-6.1-sol", "gpt-6.1-sol", "openai", "reasoning", {"reasoning_effort": "low"}),  # cannot be disabled
    Model("meta-llama/llama-4-scout", "Llama 4 Scout", "openrouter", "greedy", _pinned("deepinfra/fp8")),
    Model("mistralai/mistral-small-2603", "Mistral Small 4", "openrouter", "greedy",
          _pinned("mistral", reasoning={"effort": "none"})),
    Model("Qwen/Qwen3.8-27B", "Qwen3.8-27B", "vllm", "greedy", _THINKING_OFF_QWEN),
    Model("google/gemma-4-31b-it", "gemma-4-31B", "openrouter", "greedy",
          _pinned("novita/bf16", top_k=40, reasoning={"effort": "none"})),
    Model("deepseek-flash", "DeepSeek-V4.1-Flash", "deepseek", "greedy",
          {"top_k": 40, "thinking": {"type": "disabled"}}),
)
OLDER = (
    Model("gpt-4.1-2025-04-14", "gpt-4.1", "openai", "greedy"),
    Model("gpt-5.4-mini-2026-03-17", "gpt-5.4-mini", "openai", "reasoning", {"reasoning_effort": "none"}),
    Model("gpt-5.5-2026-04-23", "gpt-5.5", "openai", "reasoning", {"reasoning_effort": "none"}),
    Model("Qwen/Qwen3-32B", "Qwen3-32B", "vllm", "greedy", _THINKING_OFF_QWEN),
)
# Served copies of the initial run and of the gemma-4-31B and real-company follow-ups.
FOLLOW_UP = (
    Model("google/gemma-4-31B-it", "gemma-4-31B", "tensormesh", "greedy", _THINKING_OFF),
    Model("Qwen/Qwen3.8-27B-FP8", "Qwen3.8-27B (FP8)", "tensormesh", "greedy", _THINKING_OFF_QWEN),
)
MODELS = {m.id: m for m in (*CURRENT, *OLDER, *FOLLOW_UP)}


def build_request(model_id: str, system: str, user: str, max_tokens: int) -> dict:
    """The chat-completions request. `extra_body` holds the provider-specific settings."""
    model = MODELS[model_id]
    request = {"model": model.id, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "extra_body": dict(model.extra)}
    if model.sampling == "greedy":
        return {**request, "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0, "presence_penalty": 0,
                "frequency_penalty": 0}
    return {**request, ("max_completion_tokens" if model.sampling == "reasoning" else "max_tokens"): max_tokens}
