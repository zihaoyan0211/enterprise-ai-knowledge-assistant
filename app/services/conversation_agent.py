from dataclasses import dataclass
from time import perf_counter
from uuid import UUID, uuid4
import asyncio

from langgraph.checkpoint.memory import InMemorySaver

from app.rag.agent.graph import build_graph
from app.rag.agent.state import RunContext, initial_state
from app.repositories.conversation_citation import digest
from app.schemas.agent import AgentResponse
from app.services.conversation_context import HistoryContext


@dataclass(frozen=True)
class AgentExecution:
    response: AgentResponse
    evidence_hashes: dict[UUID, str]


class ConversationAgent:
    """Use the Module 08 graph, not its independently persisted topic memory."""
    def __init__(self, options):
        self.options = options

    async def run(self, owner_id, cid, chat_request, generation,
                  history: HistoryContext, progress) -> AgentExecution:
        run_id = uuid4()
        start = perf_counter()
        # Fresh saver per attempt: DB is the authoritative conversation history.
        # No persistent checkpoint can get ahead of a failed DB commit.
        graph = build_graph(InMemorySaver())
        config = {"configurable": {
            "thread_id": f"conversation:v1:{owner_id}:{cid}:{run_id}"},
            "recursion_limit": self.options.recursion_limit}
        ctx = RunContext(owner_id, chat_request, generation, self.options,
                         chat_request.question, history_context=history.text)
        state = None
        last_trace_len = 0
        async with asyncio.timeout(self.options.timeout_seconds):
            async for snapshot in graph.astream(
                initial_state(history.last_question), config=config,
                context=ctx, stream_mode="values"
            ):
                state = snapshot
                trace = snapshot.get("trace", [])
                # Never stream graph state itself (contains conversation topic).
                if len(trace) > last_trace_len:
                    last_trace_len = len(trace)
                    progress({"stage": trace[-1], "rounds": snapshot["rounds"],
                              "tool_calls": snapshot["tool_calls"]})
        if state is None or not state["completed"] or ctx.result is None:
            raise RuntimeError("Agent incomplete")
        agent = AgentResponse(
            thread_id=cid, run_id=run_id, resolved_question=ctx.resolved_question,
            intent=state["intent"], stop_reason=ctx.stop_reason,
            retrieval_rounds=state["rounds"], tool_calls=state["tool_calls"],
            trace=state["trace"], chat=ctx.result, total_usage=ctx.usage,
            latency_ms=round((perf_counter()-start)*1000, 2))
        hashes = {hit.chunk_id: digest(hit.content) for hit in
                  (ctx.selected.results if ctx.selected else [])}
        return AgentExecution(agent, hashes)
