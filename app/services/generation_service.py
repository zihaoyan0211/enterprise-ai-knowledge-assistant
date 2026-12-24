from time import perf_counter
from uuid import UUID

from app.rag.generation.citations import (
    CitationValidationError, all_claims_supported, validate_and_render,
)
from app.rag.generation.context import TokenBudget, TokenBudgetExceeded, pack_context
from app.rag.generation.contracts import (
    AnswerDraft, InvalidModelOutput, LLMClient, ModelRefusal, VerificationDraft,
)
from app.rag.generation.prompts import PROMPT_VERSION, verification_messages
from app.rag.generation.retrieval_port import RetrievalGateway
from app.schemas.chat import AbstentionReason, ChatRequest, ChatResponse, TokenUsage
from app.schemas.search import SearchRequest, SearchResponse

ABSTENTION_TEXT = "I cannot answer reliably using the available authorized evidence."


class GenerationService:
    def __init__(self, retrieval: RetrievalGateway, llm: LLMClient,
                 budget: TokenBudget, llm_model: str, verify_claims: bool = True):
        self.retrieval = retrieval
        self.llm = llm
        self.budget = budget
        self.llm_model = llm_model
        self.verify_claims = verify_claims

    async def answer(self, owner_id: UUID, request: ChatRequest) -> ChatResponse:
        start = perf_counter()
        result = await self.retrieval.search(owner_id, SearchRequest(
            query=request.retrieval_query or request.question,
            filters=request.filters,
            mode="hybrid_rerank",
            vector_mode="exact",
            top_k=request.top_k,
            use_cache=request.use_cache,
        ))
        return await self.generate_from_retrieval(owner_id, request, result, start)

    async def generate_from_retrieval(
        self, owner_id: UUID, request: ChatRequest, result: SearchResponse,
        start: float | None = None,
    ) -> ChatResponse:
        started = start if start is not None else perf_counter()
        usage = TokenUsage()
        context_chunks = 0
        estimated = 0
        verified = False

        def finish(reason: AbstentionReason | None = None,
                   answer: str = ABSTENTION_TEXT, citations=None) -> ChatResponse:
            return ChatResponse(
                status="abstained" if reason else "answered",
                answer=answer, citations=citations or [],
                abstention_reason=reason, retrieval_model=result.model_id,
                llm_model=self.llm_model, prompt_version=PROMPT_VERSION,
                retrieved_chunks=len(result.results), context_chunks=context_chunks,
                estimated_generation_input_tokens=estimated, usage=usage,
                latency_ms=round((perf_counter() - started) * 1000, 2),
                verification_performed=verified,
            )

        if not result.results:
            return finish("no_context")
        try:
            context = pack_context(request.question, result.results, self.budget)
        except TokenBudgetExceeded:
            return finish("budget_exceeded")
        context_chunks = len(context.sources)
        estimated = context.estimated_tokens
        if not context.sources:
            return finish("budget_exceeded")

        # Fresh authorization check before transmitting company data.
        async def authorized() -> bool:
            return await self.retrieval.still_authorized(
                owner_id, request.filters, result.model_id, context.sources
            )

        if not await authorized():
            return finish("sources_changed")
        try:
            generated = await self.llm.complete(context.messages, AnswerDraft)
            usage = usage.plus(generated.usage)
            draft = generated.value
            if draft.status == "insufficient_evidence":
                return finish("insufficient_evidence" if not draft.claims else "invalid_output")
            try:
                answer, citations = validate_and_render(draft, context.sources)
            except CitationValidationError:
                return finish("invalid_citations")

            if self.verify_claims:
                if not await authorized():
                    return finish("sources_changed")
                messages = verification_messages(
                    request.question, context.prompt_sources(),
                    [{"claim_id": i, **claim.model_dump()}
                     for i, claim in enumerate(draft.claims, 1)],
                )
                if not self.budget.fits(messages, VerificationDraft):
                    return finish("budget_exceeded")
                audit = await self.llm.complete(messages, VerificationDraft)
                usage = usage.plus(audit.usage)
                verified = True
                if not all_claims_supported(audit.value, len(draft.claims)):
                    return finish("verification_failed")
        except ModelRefusal:
            return finish("model_refusal")
        except InvalidModelOutput:
            return finish("invalid_output")

        # Reject stale evidence if deletion/reindexing happened during inference.
        if not await authorized():
            return finish("sources_changed")
        return finish(answer=answer, citations=citations)
