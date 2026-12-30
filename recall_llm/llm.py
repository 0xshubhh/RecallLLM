"""LLM clients. Each one is a function: question in, answer out."""
import os

import httpx


def demo_llm(question: str) -> str:
    """Placeholder so the project runs without an LLM. This is not a real answer."""
    return f"[demo mode, no LLM connected] You asked: {question}"


class OpenAICompatibleLLM:
    """Works with any server that offers /chat/completions, such as local Ollama."""

    def __init__(self, base_url: str, model: str, api_key: str = "", client: httpx.Client = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = client or httpx.Client(timeout=120)

    def __call__(self, question: str) -> str:
        response = self.client.post(
            self.url,
            headers=self.headers,
            json={"model": self.model, "messages": [{"role": "user", "content": question}]},
        )
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"]
        if not answer:
            raise ValueError("LLM returned an empty answer")
        return answer


def llm_from_env():
    """Uses demo mode unless LLM_BASE_URL and LLM_MODEL are both set."""
    base_url, model = os.getenv("LLM_BASE_URL"), os.getenv("LLM_MODEL")
    if base_url and model:
        return OpenAICompatibleLLM(base_url, model, os.getenv("LLM_API_KEY", ""))
    return demo_llm
