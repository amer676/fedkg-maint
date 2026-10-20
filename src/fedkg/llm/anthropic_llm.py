import anthropic

from fedkg.llm.base import LLM


class AnthropicLLM(LLM):
    """Claude via the official SDK. Reads ANTHROPIC_API_KEY from the environment.

    Current Claude models reject sampling params (temperature etc.); `effort` is the knob.
    Server-side fallbacks re-run a safety-declined request on another model automatically.
    """

    def __init__(self, model: str = "claude-opus-5-5", max_tokens: int = 16000, effort: str = "low", **kwargs):
        super().__init__(model, max_tokens)
        self.effort = effort
        self.client = anthropic.Anthropic()

    def generate(self, prompt: str, system: str | None = None) -> str:
        extra = {"system": system} if system else {}
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            **extra,
        )
        if resp.stop_reason == "refusal":
            return "[refused by model]"
        return "".join(b.text for b in resp.content if b.type == "text")
