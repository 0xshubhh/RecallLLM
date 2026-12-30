import httpx
import pytest
from fastapi.testclient import TestClient

from recall_llm.api import create_app
from recall_llm.cache import SemanticCache
from recall_llm.llm import OpenAICompatibleLLM

VECTORS = {"reset password": [1, 0], "forgot password": [0.95, 0.2], "weather": [0, 1]}


def client_with(llm):
    return TestClient(create_app(SemanticCache(VECTORS.get, capacity=5), llm))


def test_second_similar_question_does_not_call_llm():
    calls = []
    client = client_with(lambda q: calls.append(q) or "answer")
    first = client.post("/ask", json={"question": "reset password"}).json()
    second = client.post("/ask", json={"question": "forgot password"}).json()
    assert (first["cached"], second["cached"]) == (False, True)
    assert second["answer"] == "answer" and second["matched_question"] == "reset password"
    assert calls == ["reset password"]
    stats = client.get("/stats").json()
    assert (stats["hits"], stats["misses"], stats["hit_rate"]) == (1, 1, 0.5)


def test_llm_failure_is_not_cached():
    def broken(question):
        raise RuntimeError("down")
    client = client_with(broken)
    assert client.post("/ask", json={"question": "weather"}).status_code == 502
    assert client.get("/stats").json()["entries"] == 0


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
def test_invalid_questions_are_rejected(question):
    assert client_with(str).post("/ask", json={"question": question}).status_code == 422


def test_clear_cache():
    client = client_with(lambda q: "a")
    client.post("/ask", json={"question": "weather"})
    assert client.delete("/cache").status_code == 204
    assert client.get("/stats").json()["entries"] == 0


def test_llm_client_sends_and_reads_chat_format():
    def server(request):
        assert request.url == "http://llm/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer k"
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    fake = httpx.Client(transport=httpx.MockTransport(server))
    assert OpenAICompatibleLLM("http://llm/v1/", "m", "k", fake)("hello") == "hi"
