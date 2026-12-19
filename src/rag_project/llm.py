"""Ollama client with timeouts, retries and clear errors."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Protocol

log = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """The LLM backend cannot serve requests (not running, model missing, timeouts)."""


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLM(Protocol):
    model: str

    def generate(self, prompt: str, temperature: float | None = None) -> LLMResult: ...

    def health(self) -> dict: ...


class OllamaLLM:
    def __init__(self, host: str, model: str, timeout_s: float = 120.0, max_retries: int = 2, temperature: float = 0.1):
        import ollama

        self.model = model
        self.host = host
        self.max_retries = max_retries
        self.temperature = temperature
        self._client = ollama.Client(host=host, timeout=timeout_s)

    def generate(self, prompt: str, temperature: float | None = None) -> LLMResult:
        import httpx
        import ollama

        temp = self.temperature if temperature is None else temperature
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": temp},
                )
                return LLMResult(
                    text=resp["message"]["content"].strip(),
                    prompt_tokens=resp.get("prompt_eval_count") or 0,
                    completion_tokens=resp.get("eval_count") or 0,
                )
            except ollama.ResponseError as exc:
                if exc.status_code == 404:  # model not pulled: retrying will not help
                    raise LLMUnavailableError(
                        f"Model '{self.model}' is not available in Ollama. Run: ollama pull {self.model}"
                    ) from exc
                if exc.status_code < 500:
                    raise
                last_error = exc
            except (ConnectionError, httpx.TransportError) as exc:
                last_error = exc
            if attempt < self.max_retries:
                delay = 2**attempt
                log.warning("LLM call failed, retrying", extra={"attempt": attempt + 1, "delay_s": delay,
                                                                "error": str(last_error)})
                time.sleep(delay)
        raise LLMUnavailableError(f"Ollama at {self.host} is not reachable: {last_error}") from last_error

    def health(self) -> dict:
        try:
            names = {m.model for m in self._client.list().models}
        except Exception as exc:  # noqa: BLE001 - any failure means unhealthy
            return {"ok": False, "error": f"Ollama not reachable at {self.host}: {exc}"}
        has_model = self.model in names or f"{self.model}:latest" in names
        return {"ok": has_model, "model": self.model, **({} if has_model else {"error": "model not pulled"})}
