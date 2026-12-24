"""add document processing and staging

Revision ID: 5b15ad5dca40
Revises: 59341c15951a
Create Date: 2026-12-15 22:58:09.926804

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '5b15ad5dca40'
down_revision: Union[str, Sequence[str], None] = '59341c15951a'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:

    op.drop_constraint(
        "ck_documents_status",
        "documents",
        type_="check",
    )

    op.create_check_constraint(
        "ck_documents_status",
        "documents",
        "status IN ('pending', 'processing', "
        "'processed', 'ready', 'failed', 'deleting')",
    )

    op.add_column(
        "documents",
        sa.Column(
            "attempts",
            sa.Integer(),
            server_default="0",
            nullable=False,
        ),
    )

    op.add_column(
        "documents",
        sa.Column(
            "next_attempt_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )

    op.add_column(
        "documents",
        sa.Column(
            "processing_token",
            postgresql.UUID(as_uuid=True),
            nullable=True,
        ),
    )

    op.add_column(
        "documents",
        sa.Column(
            "lease_until",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )

    op.add_column(
        "documents",
        sa.Column(
            "processed_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )

    op.add_column(
        "documents",
        sa.Column(
            "chunk_count",
            sa.Integer(),
            server_default="0",
            nullable=False,
        ),
    )

    # Recover any legacy processing records.
    op.execute(
        "UPDATE documents SET status = 'pending' "
        "WHERE status = 'processing'"
    )

    op.create_index(
        "ix_documents_ingestion_queue",
        "documents",
        ["status", "next_attempt_at"],
    )

    op.create_table(
        "prepared_chunks",

        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
        ),

        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey(
                "documents.id",
                ondelete="CASCADE",
            ),
            nullable=False,
        ),

        sa.Column(
            "chunk_index",
            sa.Integer(),
            nullable=False,
        ),

        sa.Column(
            "content",
            sa.Text(),
            nullable=False,
        ),

        sa.Column(
            "page_number",
            sa.Integer(),
            nullable=True,
        ),

        sa.Column(
            "section",
            sa.Text(),
            nullable=True,
        ),

        sa.Column(
            "token_count",
            sa.Integer(),
            nullable=False,
        ),

        sa.Column(
            "tokenizer_model",
            sa.String(150),
            nullable=False,
        ),

        sa.Column(
            "metadata",
            postgresql.JSONB(),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),

        sa.UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_prepared_document_chunk",
        ),

        sa.CheckConstraint(
            "chunk_index >= 0 AND token_count > 0",
            name="ck_prepared_chunk_values",
        ),
    )


def downgrade() -> None:

    # Refuse downgrade while new states contain data.
    connection = op.get_bind()

    count = connection.execute(
        sa.text(
            "SELECT count(*) FROM documents "
            "WHERE status IN "
            "('processing', 'processed', 'deleting')"
        )
    ).scalar_one()

    if count:
        raise RuntimeError(
            "Resolve active documents before downgrade"
        )

    op.drop_table("prepared_chunks")

    op.drop_index(
        "ix_documents_ingestion_queue",
        table_name="documents",
    )

    for name in [
        "chunk_count",
        "processed_at",
        "lease_until",
        "processing_token",
        "next_attempt_at",
        "attempts",
    ]:
        op.drop_column("documents", name)

    op.drop_constraint(
        "ck_documents_status",
        "documents",
        type_="check",
    )

    op.create_check_constraint(
        "ck_documents_status",
        "documents",
        "status IN "
        "('pending', 'processing', 'ready', 'failed')",
    )