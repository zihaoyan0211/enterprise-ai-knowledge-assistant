from collections import defaultdict
from uuid import UUID

from app.rag.agent.contracts import EvidenceChanged
from app.schemas.search import SearchHit, SearchResponse


def novel_queries(proposals: list[str], seen: set[str], limit: int) -> list[str]:
    """Skip, never truncate, duplicate or overly long queries."""
    known = set(seen)
    output = []
    for proposal in proposals:
        query = " ".join(proposal.split())
        key = query.casefold()
        if not query or len(query) > 300 or key in known:
            continue
        known.add(key)
        output.append(query)
        if len(output) >= limit:
            break
    return output


def snapshot(hit: SearchHit) -> tuple:
    return (hit.document_id, hit.chunk_index, hit.content, hit.filename,
            hit.page_number, hit.section)


def fuse_queries(responses: list[SearchResponse], question: str,
                 top_k: int, k: int = 60) -> SearchResponse:
    """Second-level RRF across query result lists; rankings, not raw logits."""
    if not responses or k <= 0 or top_k <= 0:
        raise ValueError("Invalid fusion inputs")
    model_id = responses[0].model_id
    scores: dict[UUID, float] = defaultdict(float)
    hits: dict[UUID, SearchHit] = {}
    for response in responses:
        if response.model_id != model_id:
            raise EvidenceChanged("Embedding profile changed")
        seen = set()
        for rank, hit in enumerate(response.results, 1):
            cid = hit.chunk_id
            if cid in hits and snapshot(hit) != snapshot(hits[cid]):
                raise EvidenceChanged("Chunk changed during search")
            if cid in seen:
                continue
            seen.add(cid)
            hits[cid] = hit
            scores[cid] += 1 / (k + rank)
    ranked = sorted(scores, key=lambda cid: (-scores[cid], str(cid)))[:top_k]
    return SearchResponse(
        query=question, mode="hybrid_rerank", model_id=model_id,
        results=[hits[cid].model_copy(update={"rank": i})
                 for i, cid in enumerate(ranked, 1)],
        cache_hit=all(response.cache_hit for response in responses),
        latency_ms=sum(response.latency_ms for response in responses),
    )
