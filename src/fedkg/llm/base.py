"""Provider-agnostic LLM interface. Provider + model come from the `llm:` block of the config."""

from abc import ABC, abstractmethod

from dotenv import load_dotenv


class LLM(ABC):
    def __init__(self, model: str, max_tokens: int = 16000, **kwargs):
        self.model = model
        self.max_tokens = max_tokens

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None) -> str:
        """Text in, text out."""


class DummyLLM(LLM):
    """Offline stand-in for tests and dry runs: echoes the evidence it was given."""

    def generate(self, prompt: str, system: str | None = None) -> str:
        return "[dummy explanation] " + " | ".join(line for line in prompt.splitlines() if line.startswith("- "))[:500]


def get_llm(llm_cfg: dict) -> LLM:
    load_dotenv()  # API keys from .env
    provider = llm_cfg["provider"]
    kwargs = {k: v for k, v in llm_cfg.items() if k != "provider"}
    if provider == "dummy":
        return DummyLLM(**kwargs)
    if provider == "anthropic":
        from fedkg.llm.anthropic_llm import AnthropicLLM

        return AnthropicLLM(**kwargs)
    if provider in ("openai", "ollama"):
        from fedkg.llm.openai_compat import OpenAICompatLLM

        if provider == "ollama" and not kwargs.get("base_url"):
            kwargs["base_url"] = "http://localhost:11434/v1"
        return OpenAICompatLLM(**kwargs)
    raise ValueError(f"unknown LLM provider {provider!r}")
