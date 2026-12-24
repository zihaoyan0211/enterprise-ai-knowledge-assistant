"""add embedding indexing lifecycle

Revision ID: c68719998496
Revises: 5b15ad5dca40
Create Date: 2026-12-16 23:41:38.713713

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c68719998496'
down_revision: Union[str, Sequence[str], None] = '5b15ad5dca40'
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
        "status IN "
        "('pending', 'processing', 'processed', "
        "'indexing', 'ready', 'failed', 'deleting')",
    )

    op.add_column(
        "documents",
        sa.Column(
            "embedding_attempts",
            sa.Integer(),
            server_default="0",
            nullable=False,
        ),
    )

    op.add_column(
        "documents",
        sa.Column(
            "indexed_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )

    op.add_column(
        "documents",
        sa.Column(
            "indexed_model",
            sa.String(150),
            nullable=True,
        ),
    )


def downgrade() -> None:

    connection = op.get_bind()

    active = connection.execute(
        sa.text(
            "SELECT count(*) FROM documents "
            "WHERE status = 'indexing'"
        )
    ).scalar_one()

    if active:

        raise RuntimeError(
            "Resolve active indexing tasks before downgrade"
        )

    op.drop_column(
        "documents",
        "indexed_model",
    )

    op.drop_column(
        "documents",
        "indexed_at",
    )

    op.drop_column(
        "documents",
        "embedding_attempts",
    )

    op.drop_constraint(
        "ck_documents_status",
        "documents",
        type_="check",
    )

    op.create_check_constraint(
        "ck_documents_status",
        "documents",
        "status IN "
        "('pending', 'processing', 'processed', "
        "'ready', 'failed', 'deleting')",
    )