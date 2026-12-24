import uuid

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True,
    )

    id: uuid.UUID

    filename: str

    file_type: str

    file_size: int

    status: str

    created_at: datetime

    processed_at: datetime | None

    chunk_count: int

    indexed_at: datetime | None

    indexed_model: str | None

    embedding_attempts: int


class DocumentDeleteResponse(BaseModel):

    document_id: uuid.UUID

    status: str