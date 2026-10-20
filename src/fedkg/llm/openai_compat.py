import os

from openai import OpenAI

from fedkg.llm.base import LLM


class OpenAICompatLLM(LLM):
    """Any OpenAI-compatible chat endpoint: OpenAI itself, Ollama, vLLM, LM Studio, ...

    Uses OPENAI_API_KEY / OPENAI_BASE_URL unless `api_key` / `base_url` are given.
    """

    def __init__(self, model: str, max_tokens: int = 1024, temperature: float = 0.0, base_url: str | None = None,
                 api_key: str | None = None, **kwargs):
        super().__init__(model, max_tokens)
        self.temperature = temperature
        self.client = OpenAI(base_url=base_url or os.getenv("OPENAI_BASE_URL") or None,
                             api_key=api_key or os.getenv("OPENAI_API_KEY") or "not-needed-for-ollama")

    def generate(self, prompt: str, system: str | None = None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        resp = self.client.chat.completions.create(model=self.model, messages=messages,
                                                   max_tokens=self.max_tokens, temperature=self.temperature)
        return resp.choices[0].message.content or ""
