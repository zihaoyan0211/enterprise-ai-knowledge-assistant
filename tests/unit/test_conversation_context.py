import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.rag.generation.context import TokenBudget
from app.rag.generation.contracts import Completion, ProviderUnavailable
from app.schemas.chat import TokenUsage, CitationInfo
from app.schemas.conversation import TurnRequest
from app.services.conversation_context import ConversationOptions, TopicSummary, pack_history, summarize
from app.services.conversation_service import request_hash
from app.repositories.conversation_citation import digest, valid_citation
from frontend.api_client import APIClient, APIError, parse_sse
import httpx


def test_pack_preserves_recent_complete_questions():
    history = pack_history("Recent?", "old topic", [(1,"x"*500), (2,"Newest?")], len, 200)
    payload = json.loads(history.text)
    assert payload["recent_user_questions"] == [{"turn":2,"question":"Newest?"}]
    assert history.tokens <= 200
    assert history.last_question == "Recent?"


def test_summary_dropped_before_recent():
    history = pack_history("Recent?", "x"*1000, [(1,"Newest?")], len, 180)
    assert json.loads(history.text)["summary"] == ""
    assert "Newest?" in history.text


def test_empty_over_budget():
    assert pack_history("x"*1000,"",[],len,1).tokens == 0


def test_summary_only_contiguous_prefix():
    class LLM:
        async def complete(self, messages, schema):
            assert schema is TopicSummary
            assert json.loads(messages[-1]["content"])["older_questions"] == [
                {"turn":1,"question":"Vacation?"}]
            return Completion(TopicSummary(summary="Vacation topic"), TokenUsage(calls=1))
    gen = SimpleNamespace(llm=LLM(), budget=TokenBudget(len,10000,100,100))
    result = asyncio.run(summarize(gen, ConversationOptions(), "",0,[(1,"Vacation?"),(3,"Sick?")]))
    assert result.through == 1 and result.status == "updated"


def test_summary_failure_preserves_cursor():
    class LLM:
        async def complete(self,*args):
            raise ProviderUnavailable("secret")
    gen = SimpleNamespace(llm=LLM(), budget=TokenBudget(len,10000,100,100))
    result = asyncio.run(summarize(gen,ConversationOptions(),"Existing summary",2,[(3,"Question")]))
    assert result.through == 2 and result.text == "Existing summary" and result.status == "fallback"


def test_summary_oversized_does_not_advance():
    class LLM:
        async def complete(self,*args):
            return Completion(TopicSummary(summary="x"*5000), TokenUsage(calls=1))
    gen = SimpleNamespace(llm=LLM(), budget=TokenBudget(len,10000,100,100))
    result=asyncio.run(summarize(gen,ConversationOptions(),"",0,[(1,"A")]))
    assert result.through == 0 and result.usage.calls == 1


def test_request_hash_ignores_revision_not_question():
    turn = TurnRequest(question="Vacation?",client_turn_id=uuid4(),expected_revision=0)
    assert request_hash(turn) == request_hash(turn.model_copy(update={"expected_revision":1}))
    assert request_hash(turn) != request_hash(turn.model_copy(update={"question":"Sick?"}))


def test_valid_citation_checks_full_hash_not_only_quote():
    cid,did=uuid4(),uuid4()
    text="Vacation allowance is 15 days."
    row=SimpleNamespace(id=cid,document_id=did,filename="policy.pdf",chunk_index=0,
                        page_number=1,section=None,content=text,embedding_model="v1",indexed_model="v1")
    citation=CitationInfo(number=1,chunk_id=cid,document_id=did,filename="policy.pdf",
        chunk_index=0,page_number=1,section=None,quote="Vacation allowance",
        start_offset=0,end_offset=18)
    assert valid_citation(citation,row,digest(text),"v1")
    row.content += " Except contractors."
    assert not valid_citation(citation,row,digest(text),"v1")
    assert not valid_citation(citation,None,digest(text),"v1")


def test_sse_comments_multiline_and_incomplete_frame():
    events=list(parse_sse([": heartbeat","","event: progress",'data: {"stage":',
                           'data: "retrieve"}',"","event: final",'data: {"partial":true}']))
    assert events == [("progress",{"stage":"retrieve"})]


def test_stream_interruption_requires_final():
    def handler(request):
        return httpx.Response(200,headers={"Content-Type":"text/event-stream"},
                              text='event: delta\ndata: {"text":"draft"}\n\n')
    api=APIClient(token="fake",transport=httpx.MockTransport(handler))
    with pytest.raises(APIError,match="before final"):
        list(api.stream_turn("cid",{}))


def test_stream_auth_and_complete():
    def handler(request):
        assert request.headers["authorization"] == "Bearer fake-jwt"
        assert request.url.path == "/api/v1/conversations/cid/turns/stream"
        return httpx.Response(200,headers={"Content-Type":"text/event-stream"},
                              text='event: final\ndata: {"ok":true}\n\n')
    api=APIClient(token="fake-jwt",transport=httpx.MockTransport(handler))
    assert list(api.stream_turn("cid",{})) == [("final",{"ok":True})]


def test_stream_error_not_final():
    def handler(request):
        return httpx.Response(200,headers={"Content-Type":"text/event-stream"},
                              text='event: error\ndata: {"status":409}\n\n')
    api=APIClient(transport=httpx.MockTransport(handler))
    with pytest.raises(APIError) as exc:
        list(api.stream_turn("cid",{}))
    assert exc.value.status == 409
