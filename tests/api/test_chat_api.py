import json
from uuid import uuid4

import pytest

from app.api.routes.chat import get_generation_service
from app.rag.generation.context import TokenBudget
from app.rag.generation.contracts import (
    AnswerDraft, Claim, ClaimVerdict, Completion, EvidenceReference,
    ProviderUnavailable, VerificationDraft,
)
from app.schemas.chat import TokenUsage
from app.schemas.search import SearchHit, SearchResponse
from app.services.generation_service import GenerationService

TEXT = "Full-time employees receive 15 days of annual vacation."


class ScopedRetrieval:
    # Contract fake for the gateway; actual DB ACL integration is tested separately.
    def __init__(self):
        self.owner_id = None
        self.hit = SearchHit(chunk_id=uuid4(), document_id=uuid4(), chunk_index=0,
                            filename="employee_handbook.pdf", content=TEXT,
                            page_number=1, section=None, rank=1)
        self.requests = []

    async def search(self, owner_id, request):
        self.requests.append((owner_id, request))
        if self.owner_id is None:
            self.owner_id = owner_id
        allowed = (owner_id == self.owner_id and (
            request.filters.document_ids is None or
            self.hit.document_id in request.filters.document_ids))
        return SearchResponse(query=request.query, mode=request.mode,
                              model_id="fake-profile", results=[self.hit] if allowed else [],
                              cache_hit=False, latency_ms=0)

    async def still_authorized(self, owner_id, filters, model_id, sources):
        return owner_id == self.owner_id


class FakeLLM:
    def __init__(self):
        self.fail = False
        self.calls = 0

    async def complete(self, messages, schema):
        self.calls += 1
        if self.fail:
            raise ProviderUnavailable("private provider message")
        if schema is AnswerDraft:
            value = AnswerDraft(status="answered", claims=[Claim(
                text="Full-time employees receive 15 days of annual vacation.",
                evidence=[EvidenceReference(source_id="S1", quote=TEXT)],
            )])
        else:
            value = VerificationDraft(answers_question=True,
                verdicts=[ClaimVerdict(claim_id=1, supported=True)])
        return Completion(value, TokenUsage(calls=1, input_tokens=5, output_tokens=5))


@pytest.fixture
def chat_setup(client):
    retrieval, llm = ScopedRetrieval(), FakeLLM()
    service = GenerationService(retrieval, llm,
        TokenBudget(len, 100000, 100, 100), "fake-llm")
    client.app.dependency_overrides[get_generation_service] = lambda: service
    try:
        yield client, retrieval, llm
    finally:
        client.app.dependency_overrides.pop(get_generation_service, None)


def register_and_login(client):
    email = f"module07-{uuid4().hex}@example.com"
    password = "TestPassword-123!"
    registered = client.post("/api/v1/auth/register",
                             json={"email": email, "password": password})
    assert registered.status_code in (200, 201), registered.text
    login = client.post("/api/v1/auth/login",
                        data={"username": email, "password": password})
    assert login.status_code == 200, login.text
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


def test_chat_requires_jwt(chat_setup):
    client, _, llm = chat_setup
    assert client.post("/api/v1/chat", json={"question": "Vacation?"}).status_code == 401
    assert llm.calls == 0


def test_valid_chat(chat_setup):
    client, retrieval, llm = chat_setup
    headers = register_and_login(client)
    response = client.post("/api/v1/chat", headers=headers, json={"question": "Vacation?"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "answered"
    assert body["citations"][0]["chunk_id"] == str(retrieval.hit.chunk_id)
    assert llm.calls == 2


def test_bad_request(chat_setup):
    client, _, _ = chat_setup
    headers = register_and_login(client)
    response = client.post("/api/v1/chat", headers=headers, json={"question": " "})
    assert response.status_code == 422


def test_cross_user_scope_and_no_provider_call(chat_setup):
    client, _, llm = chat_setup
    owner = register_and_login(client)
    other = register_and_login(client)
    assert client.post("/api/v1/chat", headers=owner,
                       json={"question": "Vacation?"}).json()["status"] == "answered"
    before = llm.calls
    response = client.post("/api/v1/chat", headers=other, json={"question": "Vacation?"})
    assert response.json()["abstention_reason"] == "no_context"
    assert response.json()["citations"] == []
    assert llm.calls == before


def test_cannot_supply_owner_or_sources(chat_setup):
    client, _, _ = chat_setup
    headers = register_and_login(client)
    response = client.post("/api/v1/chat", headers=headers,
        json={"question": "Vacation?", "owner_id": str(uuid4()), "sources": []})
    assert response.status_code == 422


def test_no_document_ids_means_no_context(chat_setup):
    client, _, llm = chat_setup
    headers = register_and_login(client)
    response = client.post("/api/v1/chat", headers=headers,
        json={"question": "Vacation?", "filters": {"document_ids": []}})
    assert response.json()["abstention_reason"] == "no_context"
    assert llm.calls == 0


def test_provider_error_sanitized(chat_setup):
    client, _, llm = chat_setup
    llm.fail = True
    headers = register_and_login(client)
    response = client.post("/api/v1/chat", headers=headers, json={"question": "Vacation?"})
    assert response.status_code == 503
    assert "private provider message" not in response.text


def test_stream_matches_result(chat_setup):
    client, _, _ = chat_setup
    headers = register_and_login(client)
    with client.stream("POST", "/api/v1/chat/stream", headers=headers,
                       json={"question": "Vacation?"}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        chunks, final, event = [], None, None
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ")
            elif line.startswith("data: "):
                value = json.loads(line.removeprefix("data: "))
                if event == "delta":
                    chunks.append(value["text"])
                elif event == "final":
                    final = value
        assert final is not None
        assert final["status"] == "answered"
        assert "".join(chunks) == final["answer"]
        assert len(final["citations"]) == 1
