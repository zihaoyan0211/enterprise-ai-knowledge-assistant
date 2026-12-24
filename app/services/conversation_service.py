import asyncio
import hashlib
import json
from dataclasses import dataclass
from uuid import UUID

from app.observability.metrics import phase, record_summary, record_agent
from app.repositories.conversation import ConversationConflict, ConversationRepository
from app.repositories.conversation_citation import CitationRepository
from app.repositories.conversation_message import MessageRepository
from app.schemas.agent import AgentResponse
from app.schemas.chat import TokenUsage
from app.schemas.conversation import HistoryPage, TurnRead
from app.services.conversation_context import ConversationOptions, pack_history, summarize

REDACTED = "This answer is no longer available because its sources changed or are inaccessible."


def request_hash(payload):
    data = payload.model_dump(mode="json", exclude={"client_turn_id", "expected_revision"})
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def redact_agent(agent: AgentResponse) -> AgentResponse:
    return agent.model_copy(update={
        "stop_reason": "sources_changed",
        "chat": agent.chat.model_copy(update={
            "status": "abstained", "answer": REDACTED, "citations": [],
            "abstention_reason": "sources_changed",
        })})


@dataclass(frozen=True)
class Snapshot:
    revision: int
    last_question: str
    summary: str
    through: int
    recent: list[tuple[int, str]]
    older: list[tuple[int, str]]


class ConversationService:
    def __init__(self, session_factory, options=ConversationOptions()):
        self.factory, self.options = session_factory, options

    async def create(self, owner_id, payload):
        async with self.factory() as session, session.begin():
            return await ConversationRepository(session).create(owner_id, payload.title)

    async def list(self, owner_id, limit=50, offset=0):
        async with self.factory() as session:
            return await ConversationRepository(session).list(owner_id, limit, offset)

    async def get(self, owner_id, cid):
        async with self.factory() as session:
            repo = ConversationRepository(session)
            return repo.view(*await repo.require(owner_id, cid))

    async def rename(self, owner_id, cid, payload):
        async with self.factory() as session, session.begin():
            return await ConversationRepository(session).rename(owner_id, cid, payload.title)

    async def delete(self, owner_id, cid):
        async with self.factory() as session, session.begin():
            await ConversationRepository(session).delete(owner_id, cid)

    async def _read_turns(self, session, owner_id, cid, rows, replayed=False):
        repo = MessageRepository(session)
        messages = await repo.load_messages(cid, rows)
        citations, invalid = await CitationRepository(session).load_visible(
            owner_id, [r["assistant_message_id"] for r in rows])
        output = []
        for row in rows:
            user, assistant = messages[row["user_message_id"]], messages[row["assistant_message_id"]]
            stored = row["agent_metadata"]
            agent_data = stored["agent"]
            refs = citations.get(assistant.id, [])
            chat = {**agent_data["chat"], "answer": assistant.content,
                    "citations": refs}
            agent = AgentResponse.model_validate({**agent_data, "chat": chat})
            redacted = (assistant.id in invalid or
                        (agent.chat.status == "answered" and
                         len(refs) != stored["citation_count"]))
            # If ANY cited source is invalid, suppress the whole old answer.
            if agent.chat.status == "answered" and not refs:
                redacted = True
            if redacted:
                agent = redact_agent(agent)
            summary_usage = TokenUsage.model_validate(stored["summary_usage"])
            output.append(TurnRead(
                conversation_id=cid, client_turn_id=row["client_turn_id"], ordinal=row["ordinal"],
                user=repo.view(user), assistant=repo.view(assistant, agent.chat.answer),
                agent=agent, total_usage=agent.total_usage.plus(summary_usage),
                summary_usage=summary_usage, summary_status=stored["summary_status"],
                summary_through_turn=stored["summary_through_turn"],
                history_context_tokens=stored["history_context_tokens"],
                redacted=redacted, replayed=replayed))
        return output

    async def history(self, owner_id, cid, before=None, limit=20):
        async with self.factory() as session:
            _, state = await ConversationRepository(session).require(owner_id, cid)
            rows, next_before = await MessageRepository(session).page(cid, state["revision"], before, limit)
            items = await self._read_turns(session, owner_id, cid, rows)
            return HistoryPage(revision=state["revision"], items=items, next_before=next_before)

    async def _replay(self, session, owner_id, cid, payload, fingerprint):
        row = await MessageRepository(session).by_request(cid, payload.client_turn_id)
        if row is None:
            return None
        if row["request_hash"] != fingerprint:
            raise ConversationConflict("client_turn_id reused with different input")
        return (await self._read_turns(session, owner_id, cid, [row], replayed=True))[0]

    async def _snapshot(self, owner_id, cid, payload, fingerprint):
        async with self.factory() as session:
            _, state = await ConversationRepository(session).require(owner_id, cid)
            replay = await self._replay(session, owner_id, cid, payload, fingerprint)
            if replay is not None:
                return replay
            revision = state["revision"]
            if payload.expected_revision is not None and payload.expected_revision != revision:
                raise ConversationConflict("Conversation revision changed")
            repo = MessageRepository(session)
            recent = await repo.user_questions(cid, high=revision,
                limit=self.options.recent_turns, newest=True)
            older = await repo.user_questions(cid, low=state["summary_through_turn"],
                high=max(0, revision-self.options.recent_turns), limit=self.options.summary_batch)
            return Snapshot(revision, state["last_question"], state["summary"],
                            state["summary_through_turn"], list(reversed(recent)), older)

    async def send(self, owner_id: UUID, cid: UUID, payload, generation, agent_runner,
                   progress=lambda event: None):
        fingerprint = request_hash(payload)
        with phase("snapshot"):
            snapshot = await self._snapshot(owner_id, cid, payload, fingerprint)
        if isinstance(snapshot, TurnRead):
            progress({"stage": "replay"})
            return snapshot
        progress({"stage": "context"})
        # No DB transaction spans inference. A later competing commit is detected.
        async with asyncio.timeout(agent_runner.options.timeout_seconds):
            with phase("summary"):
                summary = await summarize(generation, self.options, snapshot.summary,
                                          snapshot.through, snapshot.older)
            record_summary(summary)
            with phase("context_pack"):
                context = pack_history(snapshot.last_question, summary.text, snapshot.recent,
                                       generation.budget.count, self.options.history_tokens)
            with phase("agent"):
                execution = await agent_runner.run(owner_id, cid, payload.chat_request(),
                                                   generation, context, progress)
            record_agent(execution.response)
        progress({"stage": "persist"})
        with phase("publish"):
            async with self.factory() as session, session.begin():
                conversations = ConversationRepository(session)
                obj, state = await conversations.require(owner_id, cid, lock=True)
                replay = await self._replay(session, owner_id, cid, payload, fingerprint)
                if replay is not None:
                    return replay
                if state["revision"] != snapshot.revision:
                    raise ConversationConflict("Conversation revision changed; refresh and retry")

                agent = execution.response
                sources = CitationRepository(session)
                if not await sources.persistable(owner_id, agent.chat, execution.evidence_hashes):
                    agent = redact_agent(agent)
                messages = MessageRepository(session)
                user, assistant = await messages.create_pair(cid, payload.question, agent.chat.answer)
                await sources.save(assistant.id, agent.chat, execution.evidence_hashes)
                # No duplicate answer or citation body in JSON metadata.
                metadata = agent.model_dump(mode="json", exclude={"chat": {"answer", "citations"}})
                info = {"agent": metadata, "citation_count": len(agent.chat.citations),
                        "summary_usage": summary.usage.model_dump(mode="json"),
                        "summary_status": summary.status, "summary_through_turn": summary.through,
                        "history_context_tokens": context.tokens}
                ordinal = snapshot.revision + 1
                await messages.record(conversation_id=cid, client_turn_id=payload.client_turn_id,
                    ordinal=ordinal, user_message_id=user.id, assistant_message_id=assistant.id,
                    request_hash=fingerprint, agent_metadata=info)
                if obj.title == "New conversation" and ordinal == 1:
                    obj.title = payload.question[:120].strip()
                last = agent.resolved_question if agent.chat.status == "answered" else snapshot.last_question
                await conversations.advance(cid, snapshot.revision, last, summary.text, summary.through)
                result = TurnRead(
                    conversation_id=cid, client_turn_id=payload.client_turn_id, ordinal=ordinal,
                    user=messages.view(user), assistant=messages.view(assistant), agent=agent,
                    total_usage=agent.total_usage.plus(summary.usage), summary_usage=summary.usage,
                    summary_status=summary.status, summary_through_turn=summary.through,
                    history_context_tokens=context.tokens)
        # Exiting session.begin commits before result is released to caller.
        return result
