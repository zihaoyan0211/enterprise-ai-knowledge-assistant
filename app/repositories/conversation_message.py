from uuid import UUID, uuid4

from sqlalchemy import insert, select

from app.models import Message
from app.models.conversation_tracking import turns
from app.repositories.conversation import now
from app.schemas.conversation import MessageRead


class MessageRepository:
    """Internal only; caller must require the owner-scoped conversation first."""
    def __init__(self, session):
        self.session = session

    async def by_request(self, cid: UUID, client_turn_id: UUID):
        return (await self.session.execute(select(turns).where(
            turns.c.conversation_id == cid, turns.c.client_turn_id == client_turn_id)
        )).mappings().one_or_none()

    async def page(self, cid: UUID, revision: int, before: int | None, limit: int):
        stmt = select(turns).where(turns.c.conversation_id == cid, turns.c.ordinal <= revision)
        if before is not None:
            stmt = stmt.where(turns.c.ordinal < before)
        rows = list((await self.session.execute(stmt.order_by(
            turns.c.ordinal.desc()).limit(limit+1))).mappings())
        more = len(rows) > limit
        page = rows[:limit]
        return list(reversed(page)), page[-1]["ordinal"] if more else None

    async def user_questions(self, cid: UUID, *, low=0, high: int, limit: int, newest=False):
        stmt = select(turns.c.ordinal, Message.content).join(
            Message, Message.id == turns.c.user_message_id
        ).where(turns.c.conversation_id == cid, Message.conversation_id == cid,
                Message.role == "user", turns.c.ordinal > low, turns.c.ordinal <= high)
        order = turns.c.ordinal.desc() if newest else turns.c.ordinal.asc()
        return [(n, content) for n, content in (await self.session.execute(
            stmt.order_by(order).limit(limit))).all()]

    async def create_pair(self, cid: UUID, question: str, answer: str):
        user = Message(id=uuid4(), conversation_id=cid, role="user", content=question, created_at=now())
        assistant = Message(id=uuid4(), conversation_id=cid, role="assistant", content=answer, created_at=now())
        self.session.add_all([user, assistant])
        await self.session.flush()
        return user, assistant

    async def record(self, **values):
        await self.session.execute(insert(turns).values(**values))

    async def load_messages(self, cid: UUID, rows):
        ids = {row[key] for row in rows for key in ("user_message_id", "assistant_message_id")}
        if not ids:
            return {}
        result = await self.session.execute(select(Message).where(
            Message.conversation_id == cid, Message.id.in_(ids)))
        return {m.id: m for m in result.scalars()}

    @staticmethod
    def view(obj, content=None):
        return MessageRead(id=obj.id, role=obj.role,
                           content=obj.content if content is None else content,
                           created_at=obj.created_at)
