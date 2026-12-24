from typing import TypeVar

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, ValidationError

from app.rag.agent.contracts import (
    ClassificationDraft, EvidenceChanged, EvidenceGrade, RetrievalPlan,
)
from app.rag.agent.fusion import fuse_queries, novel_queries
from app.rag.agent.prompts import CLASSIFY, GRADE, PLAN, messages
from app.rag.agent.state import AgentState, RunContext
from app.rag.agent.tools import make_search_tool
from app.rag.generation.context import TokenBudgetExceeded, pack_context
from app.rag.generation.contracts import InvalidModelOutput, ModelRefusal
from app.rag.generation.prompts import PROMPT_VERSION
from app.schemas.chat import ChatResponse, TokenUsage
from app.schemas.search import SearchResponse
from app.services.generation_service import ABSTENTION_TEXT

T = TypeVar("T", bound=BaseModel)


def update(state: AgentState, node: str, **values) -> dict:
    return {"trace": [*state["trace"], node], **values}


def stop(ctx: RunContext, reason, label: str) -> str:
    ctx.reason, ctx.stop_reason = reason, label
    return "abstain"


async def ask(ctx: RunContext, system: str, payload: dict, schema: type[T]) -> T:
    prompt = messages(system, payload)
    if not ctx.generation.budget.fits(prompt, schema):
        raise TokenBudgetExceeded("Agent prompt exceeds budget")
    completion = await ctx.generation.llm.complete(prompt, schema)
    ctx.usage = ctx.usage.plus(completion.usage)
    return completion.value


def model_stop(ctx: RunContext, exc: Exception) -> str:
    if isinstance(exc, ModelRefusal):
        return stop(ctx, "model_refusal", "model_refusal")
    if isinstance(exc, TokenBudgetExceeded):
        return stop(ctx, "budget_exceeded", "budget_exceeded")
    return stop(ctx, "invalid_output", "invalid_output")


async def classify(state: AgentState, runtime: Runtime[RunContext]) -> dict:
    ctx = runtime.context
    if ctx.request.filters.document_ids == []:
        return update(state, "classify", route=stop(ctx, "no_context", "empty_document_filter"))
    try:
        draft = await ask(ctx, CLASSIFY, {
            "question": ctx.request.question,
            "previous_question": state["last_question"],
            **({"conversation_context": ctx.history_context} if ctx.history_context else {}),
        }, ClassificationDraft)
        intent = draft.intent
        if intent == "non_knowledge":
            route = stop(ctx, "insufficient_evidence", "non_knowledge")
        elif intent == "follow_up" and not state["last_question"]:
            route = stop(ctx, "insufficient_evidence", "missing_memory")
        else:
            route = "plan"
        return update(state, "classify", intent=intent, route=route)
    except (InvalidModelOutput, ModelRefusal, TokenBudgetExceeded) as exc:
        return update(state, "classify", route=model_stop(ctx, exc))


async def plan(state: AgentState, runtime: Runtime[RunContext]) -> dict:
    ctx = runtime.context
    # Defensive business limit at entry, not just routing.
    if state["rounds"] >= ctx.options.max_rounds:
        return update(state, "plan", route=stop(
            ctx, "insufficient_evidence", "retrieval_exhausted"))
    try:
        draft = await ask(ctx, PLAN, {
            "question": ctx.request.question,
            "intent": state["intent"],
            "previous_question": state["last_question"] if state["intent"] == "follow_up" else "",
            "resolved_question": ctx.resolved_question,
            **({"conversation_context": ctx.history_context}
               if ctx.history_context and state["intent"] == "follow_up" else {}),
            "already_executed_queries": sorted(ctx.seen_queries),
            "missing_aspects": ctx.missing_aspects,
            "max_queries": ctx.options.max_queries_per_round,
        }, RetrievalPlan)
        if len(draft.queries) > 12 or draft.tool != "search_knowledge":
            raise InvalidModelOutput("Invalid search plan")
        if state["intent"] == "follow_up" and state["rounds"] == 0:
            standalone = draft.standalone_question.strip()
            # Validate against original chat schema, including max question length.
            if not standalone:
                raise InvalidModelOutput("Empty standalone question")
            ctx.resolved_question = type(ctx.request).model_validate({
                **ctx.request.model_dump(), "question": standalone,
            }).question
        # Ordinary questions retain original text. Retry cannot change question.
        proposals = draft.queries
        if not state["rounds"] and ctx.request.retrieval_query:
            proposals = [ctx.request.retrieval_query, *proposals]
        ctx.pending_queries = novel_queries(
            proposals, ctx.seen_queries, ctx.options.max_queries_per_round)
        if not ctx.pending_queries:
            return update(state, "plan", route=stop(
                ctx, "insufficient_evidence", "no_new_queries"))
        return update(state, "plan", route="retrieve")
    except (InvalidModelOutput, ModelRefusal, TokenBudgetExceeded, ValidationError) as exc:
        return update(state, "plan", route=model_stop(ctx, exc))


async def retrieve(state: AgentState, runtime: Runtime[RunContext]) -> dict:
    ctx = runtime.context
    tool = make_search_tool(ctx.generation.retrieval, ctx.owner_id, ctx.request)
    calls = state["tool_calls"]
    # Sequential by design: avoids concurrent MPS model usage and DB sessions.
    for query in ctx.pending_queries:
        result = await tool.ainvoke({"query": query})
        if not isinstance(result, SearchResponse):
            raise RuntimeError("Invalid tool result")
        ctx.responses.append(result)
        ctx.seen_queries.add(query.casefold())
        calls += 1
    ctx.pending_queries = []
    return update(state, "retrieve", rounds=state["rounds"] + 1,
                  tool_calls=calls, route="grade")


def retry_or_stop(state: AgentState, ctx: RunContext, reason="insufficient_evidence") -> str:
    if state["rounds"] < ctx.options.max_rounds:
        return "plan"
    return stop(ctx, reason, "retrieval_exhausted")


async def grade(state: AgentState, runtime: Runtime[RunContext]) -> dict:
    ctx = runtime.context
    try:
        fused = fuse_queries(ctx.responses, ctx.resolved_question, ctx.request.top_k)
        ctx.selected = fused
        if not fused.results:
            ctx.missing_aspects = ["No search matches; use alternative domain terms."]
            return update(state, "grade", route=retry_or_stop(state, ctx, "no_context"))

        packed = pack_context(ctx.resolved_question, fused.results, ctx.generation.budget)
        sources = packed.sources
        if not sources:
            return update(state, "grade", route=stop(ctx, "budget_exceeded", "budget_exceeded"))

        # Grade only complete chunks that also fit the Module 07 generation budget.
        # Reduce the tail if the grading prompt/schema needs additional space.
        while sources:
            payload = {"question": ctx.resolved_question,
                       "sources": [s.prompt_data() for s in sources]}
            if ctx.generation.budget.fits(messages(GRADE, payload), EvidenceGrade):
                break
            sources = sources[:-1]
        if not sources:
            return update(state, "grade", route=stop(ctx, "budget_exceeded", "budget_exceeded"))

        if not await ctx.generation.retrieval.still_authorized(
            ctx.owner_id, ctx.request.filters, fused.model_id, sources
        ):
            return update(state, "grade", route=stop(ctx, "sources_changed", "sources_changed"))

        draft = await ask(ctx, GRADE, payload, EvidenceGrade)
        known = {s.source_id for s in sources}
        if (not set(draft.supporting_ids) <= known or
                (draft.sufficient and not draft.supporting_ids)):
            raise InvalidModelOutput("Invalid evidence grade")
        # Pass exactly the graded evidence subset to generation, with stable order.
        ctx.selected = fused.model_copy(update={"results": [s.hit for s in sources]})
        ctx.missing_aspects = [
            aspect.strip()[:160] for aspect in draft.missing_aspects[:3] if aspect.strip()
        ]
        route = "generate" if draft.sufficient else retry_or_stop(state, ctx)
        return update(state, "grade", route=route)
    except EvidenceChanged:
        return update(state, "grade", route=stop(ctx, "sources_changed", "sources_changed"))
    except (InvalidModelOutput, ModelRefusal, TokenBudgetExceeded) as exc:
        return update(state, "grade", route=model_stop(ctx, exc))


async def generate(state: AgentState, runtime: Runtime[RunContext]) -> dict:
    ctx = runtime.context
    if ctx.selected is None:
        raise RuntimeError("No graded retrieval")
    request = type(ctx.request).model_validate({
        **ctx.request.model_dump(), "question": ctx.resolved_question,
    })
    result = await ctx.generation.generate_from_retrieval(
        ctx.owner_id, request, ctx.selected
    )
    ctx.usage = ctx.usage.plus(result.usage)
    ctx.result = result
    if result.status == "answered":
        ctx.stop_reason = "answered"
    elif (result.abstention_reason == "insufficient_evidence"
          and state["rounds"] < ctx.options.max_rounds):
        ctx.missing_aspects = ["Generation could not answer all required aspects."]
        ctx.result = None
        return update(state, "generate", route="plan")
    else:
        ctx.stop_reason = "generation_abstained"
    return update(state, "generate", route="finish")


async def abstain(state: AgentState, runtime: Runtime[RunContext]) -> dict:
    ctx = runtime.context
    ctx.result = ChatResponse(
        status="abstained", answer=ABSTENTION_TEXT, citations=[],
        abstention_reason=ctx.reason,
        retrieval_model=ctx.responses[0].model_id if ctx.responses else "not_used",
        llm_model=ctx.generation.llm_model, prompt_version=PROMPT_VERSION,
        retrieved_chunks=len(ctx.selected.results) if ctx.selected else 0,
        context_chunks=0, estimated_generation_input_tokens=0,
        usage=TokenUsage(), latency_ms=0, verification_performed=False,
    )
    return update(state, "abstain", route="finish")


async def finish(state: AgentState, runtime: Runtime[RunContext]) -> dict:
    ctx = runtime.context
    if ctx.result is None:
        raise RuntimeError("Agent did not produce a result")
    # Only an answered turn updates the topic; never save answer/citations here.
    return update(state, "finish", completed=True,
                  last_question=(ctx.resolved_question if ctx.result.status == "answered"
                                 else state["last_question"]))


def route(state: AgentState) -> str:
    return state["route"]


def build_graph(checkpointer):
    builder = StateGraph(AgentState, context_schema=RunContext)
    for node in (classify, plan, retrieve, grade, generate, abstain, finish):
        builder.add_node(node.__name__, node)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route, {
        "plan": "plan", "abstain": "abstain",
    })
    builder.add_conditional_edges("plan", route, {
        "retrieve": "retrieve", "abstain": "abstain",
    })
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges("grade", route, {
        "plan": "plan", "generate": "generate", "abstain": "abstain",
    })
    builder.add_conditional_edges("generate", route, {"plan": "plan", "finish": "finish"})
    builder.add_edge("abstain", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer)
