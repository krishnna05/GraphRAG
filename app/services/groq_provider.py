"""Groq chat over HTTPS. Never forward provider error bodies to the UI."""
import httpx

from app.services.llm import LanguageService


class GroqService(LanguageService):
    def __init__(self, api_key: str):
        if not api_key.strip():
            raise ValueError("Configure GROQ_API_KEY in server secrets to enable Groq.")
        self._api_key = api_key

    def chat(self, model: str, prompt: str, *, json_mode: bool) -> str:
        payload: dict[str, object] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": 3072 if json_mode else 1536,
            "temperature": 0.1,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if model.startswith("openai/gpt-oss-"):
            payload.update(reasoning_effort="low", include_reasoning=False)
        try:
            response = httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=payload, timeout=45,
            )
        except httpx.RequestError:
            raise RuntimeError("Groq is unreachable. Try again later.") from None
        if response.status_code == 429:
            raise RuntimeError("Groq quota reached. Please try again later.")
        if response.status_code in (401, 403):
            raise RuntimeError("Groq access denied. Check server credentials and model access.")
        if not response.is_success:
            raise RuntimeError(f"Groq request failed (HTTP {response.status_code}).")
        try:
            choice = response.json()["choices"][0]
            content = choice["message"]["content"]
            if choice.get("finish_reason") == "length" or not isinstance(content, str) or not content.strip():
                raise ValueError
            return content
        except (ValueError, KeyError, IndexError, TypeError):
            raise RuntimeError("Groq returned an incomplete response.") from None
