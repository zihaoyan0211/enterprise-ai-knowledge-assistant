"""Module 09 additive tables, registered on the existing ORM metadata."""
from sqlalchemy import (
    CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, JSON,
    String, Table, Text, UniqueConstraint, Uuid, func, text,
)
from sqlalchemy.dialects.postgresql import JSONB

from app.models import Conversation

metadata = Conversation.__table__.metadata
states = Table(
    "conversation_states", metadata,
    Column("conversation_id", Uuid, ForeignKey("conversations.id", ondelete="CASCADE"),
           primary_key=True),
    Column("revision", Integer, nullable=False, server_default=text("0")),
    Column("last_question", String(1000), nullable=False, server_default=text("''")),
    Column("summary", Text, nullable=False, server_default=text("''")),
    Column("summary_through_turn", Integer, nullable=False, server_default=text("0")),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("revision >= 0 AND summary_through_turn >= 0 AND summary_through_turn <= revision",
                    name="ck_conv_states_revision"),
)
turns = Table(
    "conversation_turns", metadata,
    Column("conversation_id", Uuid, ForeignKey("conversations.id", ondelete="CASCADE"),
           primary_key=True),
    Column("client_turn_id", Uuid, primary_key=True),
    Column("ordinal", Integer, nullable=False),
    Column("user_message_id", Uuid, ForeignKey("messages.id", ondelete="CASCADE"),
           nullable=False, unique=True),
    Column("assistant_message_id", Uuid, ForeignKey("messages.id", ondelete="CASCADE"),
           nullable=False, unique=True),
    Column("request_hash", String(64), nullable=False),
    Column("agent_metadata", JSON().with_variant(JSONB(), "postgresql"), nullable=False),
    UniqueConstraint("conversation_id", "ordinal", name="uq_conv_turn_ordinal"),
    CheckConstraint("ordinal > 0", name="ck_conv_turn_positive"),
)
Index("ix_conv_states_updated_at", states.c.updated_at)
