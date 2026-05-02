"""
Multi-provider LLM client with auto-detection.

Priority order (first found wins):
  GOOGLE_API_KEY   → Gemini 1.5 Flash / 2.0 Flash
  ANTHROPIC_API_KEY → Claude 3.5 Sonnet
  OPENAI_API_KEY   → GPT-4o-mini
  DEEPSEEK_API_KEY → DeepSeek Chat

Temperature = 0 for determinism (required by challenge spec).
Max retries = 2 with exponential back-off.
"""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from typing import Optional


_DEFAULT_MODELS = {
    "gemini": "gemini-2.0-flash",
    "anthropic": "claude-3-5-haiku-20241022",
    "openai": "gpt-4o-mini",
    "deepseek": "deepseek-chat",
}


class _BaseLLM(ABC):
    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        ...

    @property
    @abstractmethod
    def provider_name(self) -> str:
        ...


class _GeminiLLM(_BaseLLM):
    def __init__(self, api_key: str, model: str) -> None:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        self._model = genai.GenerativeModel(
            model_name=model,
            generation_config=genai.GenerationConfig(
                temperature=0,
                max_output_tokens=1024,
            ),
            system_instruction=None,  # will embed in prompt
        )
        self._model_name = model

    @property
    def provider_name(self) -> str:
        return f"Gemini ({self._model_name})"

    def complete(self, system: str, user: str) -> str:
        full_prompt = f"{system}\n\n{user}"
        resp = self._model.generate_content(full_prompt)
        return resp.text


class _AnthropicLLM(_BaseLLM):
    def __init__(self, api_key: str, model: str) -> None:
        import anthropic
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    @property
    def provider_name(self) -> str:
        return f"Anthropic ({self._model})"

    def complete(self, system: str, user: str) -> str:
        msg = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return msg.content[0].text


class _OpenAILLM(_BaseLLM):
    def __init__(self, api_key: str, model: str, base_url: Optional[str] = None) -> None:
        from openai import OpenAI
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)
        self._model = model

    @property
    def provider_name(self) -> str:
        return f"OpenAI ({self._model})"

    def complete(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content


class LLMClient:
    """
    Auto-detecting multi-provider LLM client.
    Falls back gracefully through the priority chain.
    """

    def __init__(self) -> None:
        self._backend: Optional[_BaseLLM] = None
        self._init_backend()

    def _init_backend(self) -> None:
        # 1. Google Gemini
        if key := os.getenv("GOOGLE_API_KEY"):
            model = os.getenv("GEMINI_MODEL", _DEFAULT_MODELS["gemini"])
            try:
                self._backend = _GeminiLLM(key, model)
                print(f"[LLMClient] Using {self._backend.provider_name}")
                return
            except Exception as e:
                print(f"[LLMClient] Gemini init failed: {e}")

        # 2. Anthropic Claude
        if key := os.getenv("ANTHROPIC_API_KEY"):
            model = os.getenv("ANTHROPIC_MODEL", _DEFAULT_MODELS["anthropic"])
            try:
                self._backend = _AnthropicLLM(key, model)
                print(f"[LLMClient] Using {self._backend.provider_name}")
                return
            except Exception as e:
                print(f"[LLMClient] Anthropic init failed: {e}")

        # 3. OpenAI
        if key := os.getenv("OPENAI_API_KEY"):
            model = os.getenv("OPENAI_MODEL", _DEFAULT_MODELS["openai"])
            try:
                self._backend = _OpenAILLM(key, model)
                print(f"[LLMClient] Using {self._backend.provider_name}")
                return
            except Exception as e:
                print(f"[LLMClient] OpenAI init failed: {e}")

        # 4. DeepSeek (OpenAI-compatible API)
        if key := os.getenv("DEEPSEEK_API_KEY"):
            model = os.getenv("DEEPSEEK_MODEL", _DEFAULT_MODELS["deepseek"])
            try:
                self._backend = _OpenAILLM(
                    key, model, base_url="https://api.deepseek.com/v1"
                )
                print(f"[LLMClient] Using DeepSeek ({model})")
                return
            except Exception as e:
                print(f"[LLMClient] DeepSeek init failed: {e}")

        print("[LLMClient] WARNING: No LLM API key found. Will use template fallback.")

    @property
    def provider_name(self) -> str:
        return self._backend.provider_name if self._backend else "template_fallback"

    @property
    def is_available(self) -> bool:
        return self._backend is not None

    def complete(self, system: str, user: str, max_retries: int = 2) -> Optional[str]:
        """
        Call the LLM with retry logic.
        Returns the raw text response, or None on total failure.
        """
        if not self._backend:
            return None

        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                return self._backend.complete(system, user)
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    wait = 2 ** attempt
                    print(f"[LLMClient] Attempt {attempt+1} failed: {e}. Retrying in {wait}s...")
                    time.sleep(wait)

        print(f"[LLMClient] All {max_retries+1} attempts failed: {last_error}")
        return None

    def complete_json(self, system: str, user: str) -> Optional[dict]:
        """
        Call the LLM and parse the first JSON object in the response.
        Returns parsed dict or None.
        """
        raw = self.complete(system, user)
        if not raw:
            return None
        return _extract_json(raw)


def _extract_json(text: str) -> Optional[dict]:
    """Extract the first valid JSON object from a (possibly markdown-wrapped) string."""
    import re
    # Strip markdown code fences
    cleaned = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    # Try full parse first
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Find first {...} block
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None
