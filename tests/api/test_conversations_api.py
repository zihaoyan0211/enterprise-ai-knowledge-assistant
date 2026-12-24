"""Existing Module 03 TestClient + isolated PostgreSQL fixture. Real repositories/graph."""
import asyncio
import hashlib
import json
from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete, select, update
from langgraph.checkpoint.memory import InMemorySaver

from app.api.routes.agent import get_agent_runtime
from app.api.routes.chat import get_generation_service
from app.api.routes.conversations import get_conversation_service
from app.models import Chunk, Citation, Document, Message
from app.models.conversation_tracking import turns
from app.rag.agent.contracts import ClassificationDraft, RetrievalPlan, EvidenceGrade
from app.rag.generation.context import TokenBudget
from app.rag.generation.contracts import (
    AnswerDraft, Claim, ClaimVerdict, Completion, EvidenceReference,
    ProviderUnavailable, VerificationDraft,
)
from app.schemas.chat import TokenUsage
from app.schemas.search import SearchHit, SearchResponse
from app.services.agent_service import AgentRuntime
from app.services.conversation_context import ConversationOptions, TopicSummary
from app.services.conversation_service import ConversationService
from app.services.generation_service import GenerationService

TEXT = "Employees receive 15 days of annual vacation."
PROFILE = "module09-test-profile"


class FakeLLM:
    def __init__(self):
        self.calls, self.fail = [], False

    async def complete(self, messages, schema):
        data = json.loads(messages[-1]["content"])
        self.calls.append((schema, data))
        if self.fail:
            raise ProviderUnavailable("private provider information")
        if schema is ClassificationDraft:
            value = ClassificationDraft(intent="follow_up" if data["question"] == "How many?"
                                        else "knowledge")
        elif schema is RetrievalPlan:
            value = RetrievalPlan(standalone_question="How many annual vacation days?",
                                  tool="search_knowledge",queries=["annual vacation"])
        elif schema is EvidenceGrade:
            value = EvidenceGrade(sufficient=True,supporting_ids=["S1"],missing_aspects=[])
        elif schema is AnswerDraft:
            value = AnswerDraft(status="answered",claims=[Claim(
                text=TEXT,evidence=[EvidenceReference(source_id="S1",quote=TEXT)])])
        elif schema is VerificationDraft:
            value = VerificationDraft(answers_question=True,verdicts=[
                ClaimVerdict(claim_id=1,supported=True)])
        elif schema is TopicSummary:
            value = TopicSummary(summary="Employee vacation topics")
        else:
            raise AssertionError(schema)
        return Completion(value,TokenUsage(input_tokens=10,output_tokens=5,calls=1))


class FakeRetrieval:
    def __init__(self, owner, doc_id, chunk_id):
        self.owner = owner
        self.hit = SearchHit(chunk_id=chunk_id,document_id=doc_id,chunk_index=0,
                             filename="module09.pdf",content=TEXT,page_number=1,section=None,rank=1)
    async def search(self, owner_id, request):
        allowed = owner_id == self.owner and (request.filters.document_ids is None or
                                             self.hit.document_id in request.filters.document_ids)
        return SearchResponse(query=request.query,mode=request.mode,model_id=PROFILE,
                              results=[self.hit] if allowed else [],cache_hit=False,latency_ms=0)
    async def still_authorized(self, owner_id, filters, model_id, sources):
        return owner_id == self.owner


def login(client):
    email = f"module09-{uuid4().hex}@example.com"
    password = "TestPassword-123!"
    r=client.post("/api/v1/auth/register",json={"email":email,"password":password})
    assert r.status_code in (200,201), r.text
    r=client.post("/api/v1/auth/login",data={"username":email,"password":password})
    assert r.status_code==200,r.text
    headers={"Authorization":f"Bearer {r.json()['access_token']}"}
    me=client.get("/api/v1/auth/me",headers=headers)
    assert me.status_code==200,me.text
    return headers,UUID(me.json()["id"])


@pytest.fixture
def setup(client,test_session_factory):
    headers,owner=login(client)
    did,cid=uuid4(),uuid4()
    async def seed():
        async with test_session_factory() as session,session.begin():
            session.add(Document(id=did,owner_id=owner,filename="module09.pdf",
                storage_key=uuid4().hex,file_type="pdf",file_size=100,
                checksum=hashlib.sha256(str(did).encode()).hexdigest(),status="ready",
                chunk_count=1,indexed_at=datetime.now(timezone.utc),indexed_model=PROFILE))
            await session.flush()
            session.add(Chunk(id=cid,document_id=did,chunk_index=0,content=TEXT,page_number=1,
                section=None,embedding_model=PROFILE,embedding=[1.0]+[0.0]*383,metadata_={}))
    asyncio.run(seed())
    llm=FakeLLM()
    generation=GenerationService(FakeRetrieval(owner,did,cid),llm,
        TokenBudget(len,100000,100,100),"fake-gemini")
    service=ConversationService(test_session_factory,ConversationOptions(recent_turns=1))
    runtime=AgentRuntime(InMemorySaver())
    overrides=client.app.dependency_overrides
    overrides[get_generation_service]=lambda:generation
    overrides[get_conversation_service]=lambda:service
    overrides[get_agent_runtime]=lambda:runtime
    try:
        yield client,headers,owner,did,cid,llm,service,generation,runtime
    finally:
        for key in (get_generation_service,get_conversation_service,get_agent_runtime):
            overrides.pop(key,None)
        async def cleanup():
            async with test_session_factory() as session,session.begin():
                await session.execute(delete(Document).where(Document.id==did))
        asyncio.run(cleanup())


def create(client,headers):
    r=client.post("/api/v1/conversations",headers=headers,json={})
    assert r.status_code==201,r.text
    return r.json()["id"]


def send(client,headers,cid,question="Vacation?",key=None,revision=None):
    return client.post(f"/api/v1/conversations/{cid}/turns",headers=headers,json={
        "question":question,"client_turn_id":str(key or uuid4()),"expected_revision":revision})


def history(client,headers,cid,**params):
    r=client.get(f"/api/v1/conversations/{cid}/messages",headers=headers,params=params)
    assert r.status_code==200,r.text
    return r.json()


def test_auth_required(setup):
    client,*_=setup
    assert client.get("/api/v1/conversations").status_code==401


def test_create_rename_list_and_delete(setup):
    client,headers,*_=setup
    cid=create(client,headers)
    r=client.patch(f"/api/v1/conversations/{cid}",headers=headers,json={"title":"Benefits"})
    assert r.status_code==200 and r.json()["title"]=="Benefits"
    assert cid in [c["id"] for c in client.get("/api/v1/conversations",headers=headers).json()]
    assert client.delete(f"/api/v1/conversations/{cid}",headers=headers).status_code==204
    assert client.get(f"/api/v1/conversations/{cid}",headers=headers).status_code==404


def test_cross_user_all_paths(setup):
    client,headers,*_=setup
    other,_=login(client)
    cid=create(client,headers)
    path=f"/api/v1/conversations/{cid}"
    assert client.get(path,headers=other).status_code==404
    assert client.patch(path,headers=other,json={"title":"oops"}).status_code==404
    assert client.delete(path,headers=other).status_code==404
    assert client.get(path+"/messages",headers=other).status_code==404
    assert send(client,other,cid).status_code==404
    assert cid not in [c["id"] for c in client.get("/api/v1/conversations",headers=other).json()]


def test_persistence_and_idempotency(setup):
    client,headers,*rest=setup
    llm=rest[3]
    cid=create(client,headers)
    key=uuid4()
    first=send(client,headers,cid,key=key,revision=0)
    assert first.status_code==200,first.text
    result=first.json()
    assert result["agent"]["chat"]["status"]=="answered" and result["agent"]["chat"]["citations"]
    before=len(llm.calls)
    replay=send(client,headers,cid,key=key,revision=0)
    assert replay.status_code==200,replay.text
    assert replay.json()["replayed"] and replay.json()["assistant"]["id"]==result["assistant"]["id"]
    assert len(llm.calls)==before
    assert history(client,headers,cid)["revision"]==1
    assert len(history(client,headers,cid)["items"])==1
    assert send(client,headers,cid,question="Different?",key=key).status_code==409


def test_revision_conflict(setup):
    client,headers,*_=setup
    cid=create(client,headers)
    assert send(client,headers,cid,revision=0).status_code==200
    assert send(client,headers,cid,revision=0).status_code==409
    assert history(client,headers,cid)["revision"]==1


def test_followup_summary_and_pagination(setup):
    client,headers,*rest=setup
    llm=rest[3]
    cid=create(client,headers)
    assert send(client,headers,cid).status_code==200
    follow=send(client,headers,cid,"How many?")
    assert follow.status_code==200,follow.text
    assert follow.json()["agent"]["resolved_question"]=="How many annual vacation days?"
    assert send(client,headers,cid,"More vacation?").status_code==200
    latest=history(client,headers,cid,limit=1)
    assert latest["items"][0]["ordinal"]==3
    older=history(client,headers,cid,before=latest["next_before"],limit=2)
    assert [t["ordinal"] for t in older["items"]]==[1,2]
    assert latest["items"][0]["summary_through_turn"]==1
    assert any("conversation_context" in data for schema,data in llm.calls
               if schema is ClassificationDraft)


def test_revoked_source_redacts_history_and_replay(setup,test_session_factory):
    client,headers,_,did,*_=setup
    cid=create(client,headers)
    key=uuid4()
    assert send(client,headers,cid,key=key).json()["agent"]["chat"]["citations"]
    async def revoke():
        async with test_session_factory() as session,session.begin():
            await session.execute(update(Document).where(Document.id==did).values(status="deleting"))
    asyncio.run(revoke())
    item=history(client,headers,cid)["items"][0]
    assert item["redacted"] and TEXT not in item["assistant"]["content"]
    assert not item["agent"]["chat"]["citations"]
    assert send(client,headers,cid,key=key).json()["redacted"]


def test_provider_failure_no_partial_turn(setup):
    client,headers,*rest=setup
    llm=rest[3]
    cid=create(client,headers)
    key=uuid4()
    llm.fail=True
    r=send(client,headers,cid,key=key)
    assert r.status_code==503 and "private provider" not in r.text
    assert history(client,headers,cid)["items"]==[]
    llm.fail=False
    assert send(client,headers,cid,key=key).status_code==200


def test_stream_order_and_commit(setup):
    client,headers,*_=setup
    cid=create(client,headers)
    r=client.post(f"/api/v1/conversations/{cid}/turns/stream",headers=headers,json={
        "question":"Vacation?","client_turn_id":str(uuid4())})
    assert r.status_code==200,r.text
    events=[]
    from frontend.api_client import parse_sse
    events=list(parse_sse(r.text.splitlines()))
    assert any(e=="progress" and d["stage"]=="retrieve" for e,d in events)
    assert events[-1][0]=="final"
    saved=events[-1][1]
    assert "".join(d["text"] for e,d in events if e=="delta")==saved["assistant"]["content"]
    assert history(client,headers,cid)["items"][0]["assistant"]["id"]==saved["assistant"]["id"]


def test_stream_error_has_no_delta_or_final(setup):
    client,headers,*rest=setup
    rest[3].fail=True
    cid=create(client,headers)
    r=client.post(f"/api/v1/conversations/{cid}/turns/stream",headers=headers,json={
        "question":"Vacation?","client_turn_id":str(uuid4())})
    from frontend.api_client import parse_sse
    events=list(parse_sse(r.text.splitlines()))
    assert events[-1][0]=="error"
    assert events[-1][1]["status"]==503
    assert all(e not in ("delta","final") for e,_ in events)
    assert history(client,headers,cid)["revision"]==0


def test_delete_cascades(setup,test_session_factory):
    client,headers,*_=setup
    cid=create(client,headers)
    body=send(client,headers,cid).json()
    mid=UUID(body["assistant"]["id"])
    assert client.delete(f"/api/v1/conversations/{cid}",headers=headers).status_code==204
    async def verify():
        async with test_session_factory() as session:
            assert await session.get(Message,mid) is None
            assert (await session.execute(select(Citation).where(Citation.message_id==mid))).scalars().first() is None
            assert (await session.execute(select(turns).where(turns.c.conversation_id==UUID(cid)))).first() is None
    asyncio.run(verify())


def test_invalid_inputs(setup):
    client,headers,*_=setup
    cid=create(client,headers)
    path=f"/api/v1/conversations/{cid}/turns"
    assert client.post(path,headers=headers,json={"question":"hi"}).status_code==422
    assert client.post(path,headers=headers,json={"question":"hi","client_turn_id":str(uuid4()),
                                                "owner_id":str(uuid4())}).status_code==422
