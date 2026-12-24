import asyncio
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import UUID, uuid4

from langgraph.checkpoint.memory import InMemorySaver

from app.rag.agent.contracts import AgentOptions, IncompleteAgentThread
from app.rag.agent.graph import build_graph
from app.rag.agent.state import RunContext, initial_state
from app.schemas.agent import AgentRequest, AgentResponse
from app.services.generation_service import GenerationService


def scoped_thread_id(owner_id: UUID, thread_id: UUID) -> str:
    # Client-supplied thread_id is never used directly as a checkpoint key.
    return f"agent:v1:{owner_id}:{thread_id}"


class AgentRuntime:
    """One per FastAPI lifespan; provider client is still request scoped."""
    def __init__(self, checkpointer, options: AgentOptions = AgentOptions()):
        self.checkpointer = checkpointer
        self.options = options
        self.graph = build_graph(checkpointer)
        # Bounded lock table; minor unrelated thread contention is acceptable.
        # Single-process lock only; deploy this reference with one worker.
        self.locks = [asyncio.Lock() for _ in range(64)]

    def _lock(self, key: str) -> asyncio.Lock:
        return self.locks[hash(key) % len(self.locks)]

    def _config(self, key: str) -> dict:
        return {"configurable": {"thread_id": key},
                "recursion_limit": self.options.recursion_limit}

    async def answer(self, owner_id: UUID, payload: AgentRequest,
                     generation: GenerationService) -> AgentResponse:
        started = perf_counter()
        thread_id = payload.thread_id or uuid4()
        key = scoped_thread_id(owner_id, thread_id)
        config = self._config(key)
        request = payload.chat_request()
        ctx = RunContext(owner_id, request, generation, self.options, request.question)
        async with asyncio.timeout(self.options.timeout_seconds):
            async with self._lock(key):
                prior = await self.graph.aget_state(config)
                if prior.values and (prior.next or not prior.values.get("completed", False)):
                    # Runtime evidence is deliberately not persisted. No blind resume.
                    raise IncompleteAgentThread("Reset thread or start a new thread")
                previous = prior.values.get("last_question", "") if prior.values else ""
                state = await self.graph.ainvoke(
                    initial_state(previous), config=config, context=ctx
                )
                if not state["completed"] or ctx.result is None:
                    raise RuntimeError("Graph incomplete")

        return AgentResponse(
            thread_id=thread_id, run_id=uuid4(),
            resolved_question=ctx.resolved_question, intent=state["intent"],
            stop_reason=ctx.stop_reason, retrieval_rounds=state["rounds"],
            tool_calls=state["tool_calls"], trace=state["trace"], chat=ctx.result,
            total_usage=ctx.usage, latency_ms=round((perf_counter() - started)*1000, 2),
        )

    async def reset(self, owner_id: UUID, thread_id: UUID) -> None:
        key = scoped_thread_id(owner_id, thread_id)
        async with asyncio.timeout(self.options.timeout_seconds):
            async with self._lock(key):
                await self.checkpointer.adelete_thread(key)


@asynccontextmanager
async def open_agent_runtime(settings):
    options = AgentOptions(settings.agent_max_rounds, settings.agent_max_queries_per_round,
                           settings.agent_timeout_seconds)
    if settings.agent_checkpoint_backend == "memory":
        yield AgentRuntime(InMemorySaver(), options)
    elif settings.agent_checkpoint_backend == "postgres":
        # The installed saver manages its own checkpoint tables.
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        dsn = str(settings.database_url).replace("postgresql+psycopg://", "postgresql://", 1)
        if not dsn.startswith(("postgresql://", "postgres://")):
            raise ValueError("Unsupported checkpoint DSN")
        # IMPORTANT: pass the yielded saver instance, not the context manager.
        async with AsyncPostgresSaver.from_conn_string(dsn) as saver:
            await saver.setup()  # dev setup; in production use a migration job
            yield AgentRuntime(saver, options)
    else:
        raise ValueError("Unknown checkpoint backend")
