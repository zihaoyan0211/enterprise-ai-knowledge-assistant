from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import delete, insert, select, update

from app.models import Conversation
from app.models.conversation_tracking import states
from app.schemas.conversation import ConversationRead


class ConversationNotFound(LookupError):
    pass


class ConversationConflict(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc)


class ConversationRepository:
    def __init__(self, session):
        self.session = session

    async def create(self, owner_id: UUID, title: str):
        obj = Conversation(id=uuid4(), owner_id=owner_id, title=title, created_at=now())
        self.session.add(obj)
        await self.session.flush()
        stamp = now()
        await self.session.execute(insert(states).values(
            conversation_id=obj.id, revision=0, last_question="", summary="",
            summary_through_turn=0, updated_at=stamp))
        return ConversationRead(id=obj.id, title=obj.title, revision=0,
                                created_at=obj.created_at, updated_at=stamp)

    async def require(self, owner_id: UUID, cid: UUID, *, lock=False):
        # One lock order for rename, delete, publish. Owner is immutable.
        stmt = select(Conversation).join(states, states.c.conversation_id == Conversation.id).where(
            Conversation.id == cid, Conversation.owner_id == owner_id)
        if lock:
            stmt = stmt.with_for_update(of=Conversation)
        obj = (await self.session.execute(stmt)).scalar_one_or_none()
        if obj is None:
            raise ConversationNotFound()
        state = (await self.session.execute(
            select(states).where(states.c.conversation_id == cid))).mappings().one_or_none()
        if state is None:
            raise ConversationNotFound()
        return obj, dict(state)

    @staticmethod
    def view(obj, state):
        return ConversationRead(id=obj.id, title=obj.title, revision=state["revision"],
                                created_at=obj.created_at, updated_at=state["updated_at"])

    async def list(self, owner_id: UUID, limit: int, offset: int):
        rows = (await self.session.execute(
            select(Conversation, states.c.revision, states.c.updated_at)
            .join(states, states.c.conversation_id == Conversation.id)
            .where(Conversation.owner_id == owner_id)
            .order_by(states.c.updated_at.desc(), Conversation.id.desc())
            .limit(limit).offset(offset))).all()
        return [ConversationRead(id=obj.id, title=obj.title, revision=revision,
                                 created_at=obj.created_at, updated_at=stamp)
                for obj, revision, stamp in rows]

    async def rename(self, owner_id: UUID, cid: UUID, title: str):
        obj, state = await self.require(owner_id, cid, lock=True)
        obj.title = title
        stamp = now()
        await self.session.execute(update(states).where(states.c.conversation_id == cid)
                                   .values(updated_at=stamp))
        await self.session.flush()
        return self.view(obj, {**state, "updated_at": stamp})

    async def delete(self, owner_id: UUID, cid: UUID):
        await self.require(owner_id, cid, lock=True)
        await self.session.execute(delete(Conversation).where(
            Conversation.id == cid, Conversation.owner_id == owner_id))

    async def advance(self, cid: UUID, revision: int, last_question: str,
                      summary: str, summary_through_turn: int):
        result = await self.session.execute(update(states).where(
            states.c.conversation_id == cid, states.c.revision == revision
        ).values(revision=revision+1, last_question=last_question, summary=summary,
                 summary_through_turn=summary_through_turn, updated_at=now()))
        if result.rowcount != 1:
            raise ConversationConflict("Conversation changed")
