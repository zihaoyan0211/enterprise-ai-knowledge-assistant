import asyncio
import json
import unittest
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from app.rag.agent.contracts import (
    AgentOptions, ClassificationDraft, EvidenceChanged, EvidenceGrade,
    IncompleteAgentThread, RetrievalPlan,
)
from app.rag.agent.fusion import fuse_queries, novel_queries
from app.rag.agent.tools import make_search_tool
from app.rag.generation.context import TokenBudget
from app.rag.generation.contracts import (
    AnswerDraft, Claim, ClaimVerdict, Completion, EvidenceReference, ProviderUnavailable,
    VerificationDraft,
)
from app.schemas.agent import AgentRequest
from app.schemas.chat import ChatRequest, TokenUsage
from app.schemas.search import SearchHit, SearchResponse
from app.services.agent_service import AgentRuntime, scoped_thread_id
from app.services.generation_service import GenerationService

TEXT = "Full-time employees receive 15 days of annual vacation."
MODEL = "fake-embedding-profile"


def hit(**overrides):
    values = dict(chunk_id=uuid4(), document_id=uuid4(), chunk_index=0,
                  filename="employee_handbook.pdf", content=TEXT, page_number=1,
                  section=None, rank=1)
    values.update(overrides)
    return SearchHit(**values)


def response(hits, query="vacation", model_id=MODEL):
    return SearchResponse(query=query, mode="hybrid_rerank", model_id=model_id,
                          results=hits, cache_hit=False, latency_ms=1)


class FakeRetrieval:
    def __init__(self, hits=None, empty_queries=()):
        self.hit = hit()
        self.hits = [self.hit] if hits is None else hits
        self.empty_queries = set(empty_queries)
        self.calls = []
        self.allowed = True

    async def search(self, owner_id, request):
        self.calls.append((owner_id, request))
        return response([] if request.query in self.empty_queries else self.hits,
                        request.query)

    async def still_authorized(self, owner_id, filters, model_id, sources):
        return self.allowed and model_id == MODEL


class FakeLLM:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.calls = []

    async def complete(self, messages, schema):
        self.calls.append((schema, json.loads(messages[-1]["content"])))
        value = next(self.outputs)
        if isinstance(value, Exception):
            raise value
        assert isinstance(value, schema), (value, schema)
        return Completion(value, TokenUsage(input_tokens=10, output_tokens=5, calls=1))


def classification(intent="knowledge"):
    return ClassificationDraft(intent=intent)


def plan(*queries, standalone="Annual vacation entitlement?"):
    return RetrievalPlan(tool="search_knowledge", queries=list(queries),
                         standalone_question=standalone)


def grade(sufficient=True, ids=None):
    return EvidenceGrade(sufficient=sufficient,
                         supporting_ids=(["S1"] if sufficient else []) if ids is None else ids,
                         missing_aspects=[] if sufficient else ["Annual entitlement"])


def answer():
    return AnswerDraft(status="answered", claims=[
        Claim(text=TEXT, evidence=[EvidenceReference(source_id="S1", quote=TEXT)])
    ])


def verify():
    return VerificationDraft(answers_question=True,
                             verdicts=[ClaimVerdict(claim_id=1, supported=True)])


def service(gateway, llm):
    return GenerationService(gateway, llm, TokenBudget(len, 100_000, 100, 100),
                             "fake-llm")


class TestFusion(unittest.TestCase):
    def test_deduplicate_queries(self):
        self.assertEqual(novel_queries([" Vacation ", "vacation", "leave", "x"*301],
                                       set(), 3), ["Vacation", "leave"])

    def test_seen_queries(self):
        self.assertEqual(novel_queries(["Vacation", "sick leave"], {"vacation"}, 1),
                         ["sick leave"])

    def test_rrf_prefers_shared_hit(self):
        a, b, c = hit(), hit(), hit()
        result = fuse_queries([response([a, b]), response([c, b])], "q", 3)
        self.assertEqual(result.results[0].chunk_id, b.chunk_id)
        self.assertEqual(len({h.chunk_id for h in result.results}), 3)

    def test_rrf_mixed_profiles(self):
        with self.assertRaises(EvidenceChanged):
            fuse_queries([response([hit()]), response([hit()], model_id="changed")], "q", 2)

    def test_rrf_changed_chunk(self):
        a = hit()
        with self.assertRaises(EvidenceChanged):
            fuse_queries([response([a]), response([a.model_copy(update={"content":"changed"})])],
                         "q", 2)

    def test_rrf_topk(self):
        result = fuse_queries([response([hit(), hit(), hit()])], "q", 1)
        self.assertEqual(len(result.results), 1)

    def test_limits(self):
        with self.assertRaises(ValueError):
            AgentOptions(max_rounds=4)


class TestAgent(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.saver = InMemorySaver()
        self.runtime = AgentRuntime(self.saver)
        self.owner = uuid4()

    async def run_case(self, *outputs, gateway=None, payload=None):
        gateway = gateway or FakeRetrieval()
        llm = FakeLLM(*outputs)
        result = await self.runtime.answer(self.owner, payload or AgentRequest(
            question="Vacation?"), service(gateway, llm))
        return result, gateway, llm

    async def test_answer_path(self):
        result, gateway, _ = await self.run_case(
            classification(), plan("vacation", "paid annual leave"), grade(), answer(), verify())
        self.assertEqual(result.chat.status, "answered")
        self.assertEqual(result.trace, ["classify", "plan", "retrieve", "grade", "generate", "finish"])
        self.assertEqual(result.tool_calls, 2)
        self.assertEqual(result.total_usage.calls, 5)
        self.assertEqual(result.retrieval_rounds, 1)
        self.assertTrue(all(owner == self.owner for owner, _ in gateway.calls))

    async def test_retry_on_empty_results(self):
        result, _, _ = await self.run_case(
            classification(), plan("wrong"), plan("vacation"), grade(), answer(), verify(),
            gateway=FakeRetrieval(empty_queries={"wrong"}))
        self.assertEqual(result.chat.status, "answered")
        self.assertEqual(result.retrieval_rounds, 2)

    async def test_retry_insufficient_grade(self):
        result, _, _ = await self.run_case(
            classification(), plan("first"), grade(False), plan("second"), grade(), answer(), verify())
        self.assertEqual(result.retrieval_rounds, 2)
        self.assertEqual(result.chat.status, "answered")

    async def test_max_rounds(self):
        result, _, _ = await self.run_case(
            classification(), plan("first"), grade(False),
            plan("second"), grade(False))
        self.assertEqual(result.stop_reason, "retrieval_exhausted")
        self.assertEqual(result.retrieval_rounds, 2)
        self.assertEqual(result.chat.status, "abstained")

    async def test_duplicate_queries_stop(self):
        result, _, _ = await self.run_case(
            classification(), plan("vacation"), grade(False), plan(" VACATION "))
        self.assertEqual(result.stop_reason, "no_new_queries")
        self.assertEqual(result.tool_calls, 1)

    async def test_query_count_cap(self):
        result, _, _ = await self.run_case(
            classification(), plan("one","two","three","four"), grade(), answer(), verify())
        self.assertEqual(result.tool_calls, 3)

    async def test_non_knowledge(self):
        result, gateway, _ = await self.run_case(classification("non_knowledge"))
        self.assertEqual(result.stop_reason, "non_knowledge")
        self.assertEqual(gateway.calls, [])

    async def test_empty_document_filter(self):
        result, gateway, llm = await self.run_case(payload=AgentRequest(
            question="Vacation?", filters={"document_ids": []}))
        self.assertEqual(result.chat.abstention_reason, "no_context")
        self.assertEqual(gateway.calls, [])
        self.assertEqual(llm.calls, [])

    async def test_followup_without_memory(self):
        result, gateway, _ = await self.run_case(classification("follow_up"))
        self.assertEqual(result.stop_reason, "missing_memory")
        self.assertFalse(gateway.calls)

    async def test_memory_followup_and_isolation(self):
        first, gateway, _ = await self.run_case(
            classification(), plan("vacation"), grade(), answer(), verify())
        thread = first.thread_id
        follow, _, llm = await self.run_case(
            classification("follow_up"), plan("annual leave", standalone="Annual vacation for staff?"),
            grade(), answer(), verify(), gateway=gateway,
            payload=AgentRequest(question="How many?", thread_id=thread))
        self.assertEqual(follow.resolved_question, "Annual vacation for staff?")
        self.assertEqual(llm.calls[0][1]["previous_question"], "Vacation?")
        other_llm = FakeLLM(classification("follow_up"))
        other = await self.runtime.answer(uuid4(), AgentRequest(
            question="How many?", thread_id=thread), service(gateway, other_llm))
        self.assertEqual(other.stop_reason, "missing_memory")
        self.assertEqual(other_llm.calls[0][1]["previous_question"], "")

    async def test_reset_thread(self):
        first, _, _ = await self.run_case(
            classification(), plan("vacation"), grade(), answer(), verify())
        await self.runtime.reset(self.owner, first.thread_id)
        next_result, _, _ = await self.run_case(classification("follow_up"),
            payload=AgentRequest(question="How many?", thread_id=first.thread_id))
        self.assertEqual(next_result.stop_reason, "missing_memory")

    async def test_checkpoint_no_evidence_or_answers(self):
        result, _, _ = await self.run_case(
            classification(), plan("vacation"), grade(), answer(), verify())
        config = {"configurable": {"thread_id": scoped_thread_id(self.owner,result.thread_id)}}
        async for stored in self.saver.alist(config):
            raw = repr(stored.checkpoint)
            self.assertNotIn(TEXT, raw)
            self.assertNotIn("employee_handbook.pdf", raw)
            self.assertNotIn("source_id", raw)
        state = await self.runtime.graph.aget_state(config)
        self.assertTrue(state.values["completed"])

    async def test_grade_unknown_source(self):
        result, _, _ = await self.run_case(
            classification(), plan("vacation"), grade(ids=["S404"]))
        self.assertEqual(result.chat.abstention_reason, "invalid_output")

    async def test_stale_before_grading(self):
        gateway = FakeRetrieval()
        gateway.allowed = False
        result, _, llm = await self.run_case(
            classification(), plan("vacation"), gateway=gateway)
        self.assertEqual(result.stop_reason, "sources_changed")
        self.assertEqual(len(llm.calls), 2)

    async def test_module07_abstention_retry(self):
        result, _, _ = await self.run_case(
            classification(), plan("first"), grade(),
            AnswerDraft(status="insufficient_evidence", claims=[]),
            plan("second"), grade(), answer(), verify())
        self.assertEqual(result.chat.status, "answered")
        self.assertEqual(result.retrieval_rounds, 2)
        self.assertEqual(result.total_usage.calls, 8)

    async def test_provider_failure_and_incomplete_thread(self):
        thread = uuid4()
        with self.assertRaises(ProviderUnavailable):
            await self.run_case(classification(), ProviderUnavailable("private"),
                                payload=AgentRequest(question="Vacation?", thread_id=thread))
        with self.assertRaises(IncompleteAgentThread):
            await self.run_case(classification(), payload=AgentRequest(
                question="Vacation?", thread_id=thread))
        await self.runtime.reset(self.owner, thread)
        result, _, _ = await self.run_case(classification("non_knowledge"),
            payload=AgentRequest(question="Hello", thread_id=thread))
        self.assertEqual(result.stop_reason, "non_knowledge")

    async def test_timeout(self):
        class SlowLLM:
            async def complete(self, messages, schema):
                await asyncio.sleep(2)
        rt = AgentRuntime(InMemorySaver(), AgentOptions(timeout_seconds=1))
        with self.assertRaises(TimeoutError):
            await rt.answer(self.owner, AgentRequest(question="Vacation?"),
                            service(FakeRetrieval(), SlowLLM()))

    async def test_tool_scope_bound_by_server(self):
        gateway = FakeRetrieval()
        doc = uuid4()
        tool = make_search_tool(gateway, self.owner, ChatRequest(
            question="Vacation?", filters={"document_ids": [doc]}))
        await tool.ainvoke({"query": "annual leave"})
        owner, request = gateway.calls[0]
        self.assertEqual(owner, self.owner)
        self.assertEqual(request.filters.document_ids, [doc])
        with self.assertRaises(Exception):
            await tool.ainvoke({"query": "leave", "owner_id": str(uuid4())})
