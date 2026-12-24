from hashlib import sha256
from uuid import UUID, uuid4

from pydantic import ValidationError
from sqlalchemy import select

from app.models import Chunk, Citation, Document
from app.schemas.chat import CitationInfo


def digest(content: str) -> str:
    return sha256(content.encode("utf-8")).hexdigest()


def valid_citation(citation: CitationInfo, row, expected_hash: str, profile: str) -> bool:
    if row is None:
        return False
    start, end = citation.start_offset, citation.end_offset
    return bool(citation.quote and 0 <= start < end <= len(row.content)
                and row.content[start:end] == citation.quote
                and row.document_id == citation.document_id
                and row.filename == citation.filename
                and row.chunk_index == citation.chunk_index
                and row.page_number == citation.page_number
                and row.section == citation.section
                and row.embedding_model == profile and row.indexed_model == profile
                and digest(row.content) == expected_hash)


class CitationRepository:
    def __init__(self, session):
        self.session = session

    async def live_chunks(self, owner_id: UUID, ids, *, lock=False):
        if not ids:
            return {}
        stmt = select(
            Chunk.id, Chunk.document_id, Chunk.content, Chunk.chunk_index,
            Chunk.page_number, Chunk.section, Chunk.embedding_model,
            Document.filename, Document.indexed_model,
        ).join(Document, Document.id == Chunk.document_id).where(
            Chunk.id.in_(ids), Document.owner_id == owner_id, Document.status == "ready"
        ).order_by(Chunk.document_id, Chunk.id)
        # Short commit-stage locks; never held during provider calls.
        if lock:
            stmt = stmt.with_for_update(read=True, of=(Document, Chunk))
        return {row.id: row for row in (await self.session.execute(stmt)).all()}

    async def persistable(self, owner_id, chat, hashes):
        if chat.status != "answered":
            return not chat.citations
        if not chat.citations or len(hashes) == 0:
            return False
        rows = await self.live_chunks(owner_id, list(hashes), lock=True)
        profile = chat.retrieval_model
        if any(cid not in rows or digest(rows[cid].content) != stamp
               or rows[cid].embedding_model != profile or rows[cid].indexed_model != profile
               for cid, stamp in hashes.items()):
            return False
        return all(c.chunk_id in hashes and valid_citation(c, rows.get(c.chunk_id),
                   hashes[c.chunk_id], profile) for c in chat.citations)

    async def save(self, assistant_id, chat, hashes):
        for c in chat.citations:
            self.session.add(Citation(
                id=uuid4(), message_id=assistant_id, chunk_id=c.chunk_id,
                citation_number=c.number,
                source_snapshot={**c.model_dump(mode="json"),
                                 "content_sha256": hashes[c.chunk_id],
                                 "embedding_model": chat.retrieval_model}))
        await self.session.flush()

    async def load_visible(self, owner_id, message_ids):
        """Returns (message_id -> citations, messages with any invalid citation)."""
        if not message_ids:
            return {}, set()
        citations = list((await self.session.execute(select(Citation).where(
            Citation.message_id.in_(message_ids)).order_by(
            Citation.message_id, Citation.citation_number))).scalars())
        live = await self.live_chunks(owner_id, {c.chunk_id for c in citations if c.chunk_id})
        visible, invalid = {}, set()
        for c in citations:
            try:
                snapshot = dict(c.source_snapshot)
                stamp, profile = snapshot.pop("content_sha256"), snapshot.pop("embedding_model")
                info = CitationInfo.model_validate(snapshot)
                if (info.chunk_id != c.chunk_id or c.citation_number != info.number or
                        not valid_citation(info, live.get(c.chunk_id), stamp, profile)):
                    invalid.add(c.message_id)
                    continue
                visible.setdefault(c.message_id, []).append(info)
            except (ValidationError, KeyError, ValueError, TypeError):
                invalid.add(c.message_id)
        for mid in invalid:
            visible.pop(mid, None)
        return visible, invalid
