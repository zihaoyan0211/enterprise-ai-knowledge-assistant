"""Use existing Module 03 TestClient and isolated DB; no cloud LLM calls."""
import json
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.api.routes.agent import get_agent_runtime
from app.api.routes.chat import get_generation_service
from app.rag.agent.contracts import ClassificationDraft, EvidenceGrade, RetrievalPlan
from app.rag.generation.context import TokenBudget
from app.rag.generation.contracts import (
    AnswerDraft, Claim, ClaimVerdict, Completion, EvidenceReference, ProviderUnavailable,
    VerificationDraft,
)
from app.schemas.chat import TokenUsage
from app.schemas.search import SearchHit, SearchResponse
from app.services.agent_service import AgentRuntime
from app.services.generation_service import GenerationService

TEXT = "Full-time employees receive 15 days of annual vacation."


class FakeScopedRetrieval:
    def __init__(self):
        self.owner = None
        self.calls = []
        self.hit = SearchHit(chunk_id=uuid4(), document_id=uuid4(), chunk_index=0,
                             filename="employee_handbook.pdf", content=TEXT,
                             page_number=1, section=None, rank=1)

    async def search(self, owner_id, request):
        self.calls.append((owner_id, request))
        if self.owner is None:
            self.owner = owner_id
        allowed = (owner_id == self.owner and
                   (request.filters.document_ids is None or
                    self.hit.document_id in request.filters.document_ids))
        return SearchResponse(query=request.query, mode=request.mode,
                              model_id="fake-profile", results=[self.hit] if allowed else [],
                              cache_hit=False, latency_ms=0)

    async def still_authorized(self, owner_id, filters, model_id, sources):
        return owner_id == self.owner


class FakeAgentLLM:
    def __init__(self):
        self.fail = False
        self.calls = []

    async def complete(self, messages, schema):
        payload = json.loads(messages[-1]["content"])
        self.calls.append((schema, payload))
        if self.fail:
            raise ProviderUnavailable("private provider message")
        if schema is ClassificationDraft:
            value = ClassificationDraft(intent="follow_up" if payload["question"] == "How many?"
                                        else "knowledge")
        elif schema is RetrievalPlan:
            value = RetrievalPlan(tool="search_knowledge",
                                  queries=["vacation", "annual leave"],
                                  standalone_question="How many annual vacation days?")
        elif schema is EvidenceGrade:
            value = EvidenceGrade(sufficient=True, supporting_ids=["S1"], missing_aspects=[])
        elif schema is AnswerDraft:
            value = AnswerDraft(status="answered", claims=[Claim(
                text=TEXT, evidence=[EvidenceReference(source_id="S1", quote=TEXT)])])
        elif schema is VerificationDraft:
            value = VerificationDraft(answers_question=True,
                                      verdicts=[ClaimVerdict(claim_id=1, supported=True)])
        else:
            raise AssertionError(schema)
        return Completion(value, TokenUsage(calls=1, input_tokens=10, output_tokens=5))


@pytest.fixture
def agent_setup(client):
    llm, gateway = FakeAgentLLM(), FakeScopedRetrieval()
    runtime = AgentRuntime(InMemorySaver())
    generation = GenerationService(gateway, llm,
        TokenBudget(len, 100000, 100, 100), "fake-llm")
    overrides = client.app.dependency_overrides
    overrides[get_agent_runtime] = lambda: runtime
    overrides[get_generation_service] = lambda: generation
    try:
        yield client, llm, gateway
    finally:
        overrides.pop(get_agent_runtime, None)
        overrides.pop(get_generation_service, None)


def login(client):
    email = f"module08-{uuid4().hex}@example.com"
    password = "TestPassword-123!"
    response = client.post("/api/v1/auth/register", json={"email": email, "password": password})
    assert response.status_code in (200, 201), response.text
    response = client.post("/api/v1/auth/login", data={"username": email, "password": password})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def ask(client, headers, question="Vacation?", **kwargs):
    return client.post("/api/v1/agent/chat", headers=headers,
                       json={"question": question, **kwargs})


def test_agent_requires_jwt(agent_setup):
    client, llm, _ = agent_setup
    assert ask(client, {}).status_code == 401
    assert client.delete(f"/api/v1/agent/threads/{uuid4()}").status_code == 401
    assert not llm.calls


def test_agent_success(agent_setup):
    client, _, _ = agent_setup
    result = ask(client, login(client))
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["chat"]["status"] == "answered"
    assert body["chat"]["citations"]
    assert body["tool_calls"] == 2
    assert body["total_usage"]["calls"] == 5


def test_agent_rejects_owner_id_and_invalid_thread(agent_setup):
    client, _, _ = agent_setup
    headers = login(client)
    assert ask(client, headers, owner_id=str(uuid4())).status_code == 422
    assert ask(client, headers, thread_id="invalid").status_code == 422
    assert ask(client, headers, retrieval_query="x"*301).status_code == 422


def test_agent_followup(agent_setup):
    client, _, _ = agent_setup
    headers = login(client)
    first = ask(client, headers).json()
    follow = ask(client, headers, "How many?", thread_id=first["thread_id"]).json()
    assert follow["intent"] == "follow_up"
    assert follow["chat"]["status"] == "answered"
    assert follow["resolved_question"] == "How many annual vacation days?"


def test_agent_cross_user_memory_and_reset(agent_setup):
    client, _, _ = agent_setup
    owner, other = login(client), login(client)
    first = ask(client, owner).json()
    thread = first["thread_id"]
    other_follow = ask(client, other, "How many?", thread_id=thread).json()
    assert other_follow["stop_reason"] == "missing_memory"
    assert client.delete(f"/api/v1/agent/threads/{thread}", headers=other).status_code == 204
    follow = ask(client, owner, "How many?", thread_id=thread).json()
    assert follow["chat"]["status"] == "answered"


def test_agent_cross_user_retrieval(agent_setup):
    client, _, gateway = agent_setup
    owner, other = login(client), login(client)
    assert ask(client, owner).json()["chat"]["status"] == "answered"
    body = ask(client, other, filters={"document_ids": [str(gateway.hit.document_id)]}).json()
    assert body["chat"]["status"] == "abstained"
    assert body["chat"]["citations"] == []


def test_agent_reset(agent_setup):
    client, _, _ = agent_setup
    headers = login(client)
    thread = ask(client, headers).json()["thread_id"]
    assert client.delete(f"/api/v1/agent/threads/{thread}", headers=headers).status_code == 204
    response = ask(client, headers, "How many?", thread_id=thread).json()
    assert response["stop_reason"] == "missing_memory"


def test_empty_document_filter(agent_setup):
    client, llm, _ = agent_setup
    result = ask(client, login(client), filters={"document_ids": []}).json()
    assert result["chat"]["abstention_reason"] == "no_context"
    assert not llm.calls


def test_provider_error_and_reset(agent_setup):
    client, llm, _ = agent_setup
    headers, thread = login(client), str(uuid4())
    llm.fail = True
    failure = ask(client, headers, thread_id=thread)
    assert failure.status_code == 503
    assert "private provider message" not in failure.text
    llm.fail = False
    assert ask(client, headers, thread_id=thread).status_code == 409
    assert client.delete(f"/api/v1/agent/threads/{thread}", headers=headers).status_code == 204
    assert ask(client, headers, thread_id=thread).status_code == 200


def test_postgres_checkpoint_survives_new_saver(test_database_url):
    """Local isolated PostgreSQL test; do not run against production."""
    import asyncio
    from types import SimpleNamespace
    from app.schemas.agent import AgentRequest
    from app.services.agent_service import open_agent_runtime

    async def scenario():
        settings = SimpleNamespace(
            agent_checkpoint_backend="postgres", database_url=test_database_url,
            agent_max_rounds=2, agent_max_queries_per_round=3,
            agent_timeout_seconds=30,
        )
        owner_id, thread_id = uuid4(), uuid4()
        llm, gateway = FakeAgentLLM(), FakeScopedRetrieval()
        generation = GenerationService(gateway, llm,
            TokenBudget(len, 100000, 100, 100), "fake-llm")
        async with open_agent_runtime(settings) as runtime:
            first = await runtime.answer(owner_id, AgentRequest(question="Vacation?",
                thread_id=thread_id), generation)
            assert first.chat.status == "answered"
        # Connection and compiled graph are reconstructed.
        async with open_agent_runtime(settings) as runtime:
            try:
                second = await runtime.answer(owner_id, AgentRequest(question="How many?",
                    thread_id=thread_id), generation)
                assert second.chat.status == "answered"
                assert second.resolved_question == "How many annual vacation days?"
            finally:
                await runtime.reset(owner_id, thread_id)

    asyncio.run(scenario())
