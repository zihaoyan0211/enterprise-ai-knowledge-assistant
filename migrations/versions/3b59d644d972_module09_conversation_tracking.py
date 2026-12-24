"""module09 conversation tracking

Revision ID: 3b59d644d972
Revises: c39dc37123b7
Create Date: 2026-12-22 10:53:44.633145

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB


# revision identifiers, used by Alembic.
revision: str = '3b59d644d972'
down_revision: Union[str, Sequence[str], None] = 'c68719998496'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade():
    op.create_table(
        "conversation_states",
        sa.Column("conversation_id", sa.Uuid(), sa.ForeignKey("conversations.id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("revision", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("last_question", sa.String(1000), nullable=False, server_default=sa.text("''")),
        sa.Column("summary", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("summary_through_turn", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("revision >= 0 AND summary_through_turn >= 0 AND summary_through_turn <= revision",
                           name="ck_conv_states_revision"),
    )
    op.create_index("ix_conv_states_updated_at", "conversation_states", ["updated_at"])
    op.create_table(
        "conversation_turns",
        sa.Column("conversation_id", sa.Uuid(), sa.ForeignKey("conversations.id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("client_turn_id", sa.Uuid(), primary_key=True),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("user_message_id", sa.Uuid(), sa.ForeignKey("messages.id", ondelete="CASCADE"),
                  nullable=False, unique=True),
        sa.Column("assistant_message_id", sa.Uuid(), sa.ForeignKey("messages.id", ondelete="CASCADE"),
                  nullable=False, unique=True),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("agent_metadata", JSONB(), nullable=False),
        sa.UniqueConstraint("conversation_id", "ordinal", name="uq_conv_turn_ordinal"),
        sa.CheckConstraint("ordinal > 0", name="ck_conv_turn_positive"),
    )
    # Only empty pre-module conversations can be safely initialized without
    # inventing turn pairings/roles for legacy message rows.
    op.execute(sa.text("""
        INSERT INTO conversation_states(conversation_id, updated_at)
        SELECT c.id, c.created_at FROM conversations c
        WHERE NOT EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id=c.id)
    """))


def downgrade():
    # Loses Module 09 turn metadata; original message/citation rows remain.
    op.drop_table("conversation_turns")
    op.drop_index("ix_conv_states_updated_at", table_name="conversation_states")
    op.drop_table("conversation_states")
