import asyncio
import uuid

from datetime import timedelta

import pymupdf
import pytest

import io

from docx import Document as WordDocument

from sqlalchemy import select, delete, update

from app.core.config import get_settings

from app.models.document import Document
from app.models.prepared_chunk import PreparedChunk

from app.services.document_service import build_storage

from app.workers.ingestion import fail_claim

from app.workers.ingestion import (
    run_once,
    claim_next,
    complete_claim,
    prepare_document,
    utcnow,
)


PASSWORD = "TestPassword123!"


# Test Helpers
@pytest.fixture
def local_settings(tmp_path, monkeypatch):

    settings = get_settings()

    monkeypatch.setattr(
        settings,
        "upload_dir",
        str(tmp_path),
    )

    return settings


@pytest.fixture
def pdf_bytes():

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Employees receive 15 days of annual leave.",
        )

        return pdf.tobytes()


def register_user(client):

    email = (
        f"{uuid.uuid4().hex}@example.com"
    )

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": PASSWORD,
        },
    )

    assert response.status_code == 201

    response = client.post(
        "/api/v1/auth/login",
        data={
            "username": email,
            "password": PASSWORD,
        },
    )

    assert response.status_code == 200

    token = response.json()["access_token"]

    return {
        "Authorization": f"Bearer {token}"
    }


def upload_pdf(client, headers, content):

    return client.post(
        "/api/v1/documents",
        headers=headers,
        files={
            "file": (
                "handbook.pdf",
                content,
                "application/pdf",
            )
        },
    )

# Test Isolated Queue
@pytest.fixture
def isolated_queue(test_session_factory):

    async def clear_test_queue():

        async with test_session_factory() as session:

            async with session.begin():

                await session.execute(
                    delete(Document).where(
                        Document.status.in_([
                            "pending",
                            "processing",
                            "processed",
                            "indexing",
                            "failed",
                            "deleting",
                        ])
                    )
                )

    asyncio.run(clear_test_queue())

    yield

    asyncio.run(clear_test_queue())


# Api Validation Tests
def test_upload_requires_authentication(
    client,
    pdf_bytes,
    local_settings,
):

    response = upload_pdf(
        client,
        {},
        pdf_bytes,
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "filename, content, status_code",
    [
        ("malware.exe", b"sample", 415),
        ("fake.pdf", b"invalid pdf", 415),
        ("empty.pdf", b"", 400),
    ],
)
def test_invalid_file_rejected(
    client,
    local_settings,
    filename,
    content,
    status_code,
):

    headers = register_user(client)

    response = client.post(
        "/api/v1/documents",
        headers=headers,
        files={
            "file": (
                filename,
                content,
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == status_code


# Test Upload, Process, and Delete
def test_upload_process_and_delete(
    client,
    test_session_factory,
    isolated_queue,
    local_settings,
    fake_tokenizer,
    pdf_bytes,
):

    alice = register_user(client)

    bob = register_user(client)

    uploaded = upload_pdf(
        client,
        alice,
        pdf_bytes,
    )

    assert uploaded.status_code == 202

    data = uploaded.json()

    assert data["status"] == "pending"

    document_id = uuid.UUID(data["id"])

    url = f"/api/v1/documents/{document_id}"

    # Bob cannot access or delete Alice's document.
    assert client.get(
        url,
        headers=bob,
    ).status_code == 404

    assert client.delete(
        url,
        headers=bob,
    ).status_code == 404

    storage = build_storage()

    async def get_storage_key():

        async with test_session_factory() as session:

            document = await session.get(
                Document,
                document_id,
            )

            return document.storage_key

    storage_key = asyncio.run(
        get_storage_key()
    )

    assert storage.resolve_key(
        storage_key
    ).exists()

    # Simulate one worker iteration.
    worked = asyncio.run(
        run_once(
            test_session_factory,
            storage,
            fake_tokenizer,
            local_settings,
        )
    )

    assert worked

    response = client.get(
        url,
        headers=alice,
    )

    assert response.status_code == 200

    assert response.json()["status"] == "processed"

    assert response.json()["chunk_count"] > 0

    async def read_chunks():

        async with test_session_factory() as session:

            result = await session.scalars(
                select(PreparedChunk).where(
                    PreparedChunk.document_id
                    == document_id
                )
            )

            return list(result)

    chunks = asyncio.run(read_chunks())

    assert len(chunks) > 0

    assert chunks[0].page_number == 1

    assert "annual leave" in chunks[0].content

    deleted = client.delete(
        url,
        headers=alice,
    )

    assert deleted.status_code == 202

    assert deleted.json()["status"] == "deleting"

    assert asyncio.run(
        run_once(
            test_session_factory,
            storage,
            fake_tokenizer,
            local_settings,
        )
    )

    assert client.get(
        url,
        headers=alice,
    ).status_code == 404

    assert not storage.resolve_key(
        storage_key
    ).exists()

    assert asyncio.run(read_chunks()) == []


# Worker Crash Recovery Test
def test_expired_lease_is_recovered(
    client,
    test_session_factory,
    isolated_queue,
    local_settings,
    fake_tokenizer,
    pdf_bytes,
):

    headers = register_user(client)

    response = upload_pdf(
        client,
        headers,
        pdf_bytes,
    )

    assert response.status_code == 202

    async def recover():

        first_claim = await claim_next(
            test_session_factory,
            local_settings,
        )

        assert first_claim is not None

        # Simulate a crashed worker with an expired lease.
        async with test_session_factory() as session:

            async with session.begin():

                await session.execute(
                    update(Document)
                    .where(
                        Document.id
                        == first_claim.document_id
                    )
                    .values(
                        lease_until=(
                            utcnow()
                            - timedelta(seconds=1)
                        )
                    )
                )

        second_claim = await claim_next(
            test_session_factory,
            local_settings,
        )

        assert second_claim is not None

        assert (
            second_claim.document_id
            == first_claim.document_id
        )

        assert (
            second_claim.token != first_claim.token
        )

        assert second_claim.attempts == 2

        storage = build_storage()

        drafts = prepare_document(
            second_claim,
            storage,
            fake_tokenizer,
            local_settings,
        )

        # The old worker must not overwrite the result.
        accepted_old = await complete_claim(
            test_session_factory,
            first_claim,
            drafts,
            local_settings,
        )

        assert accepted_old is False

        accepted_new = await complete_claim(
            test_session_factory,
            second_claim,
            drafts,
            local_settings,
        )

        assert accepted_new is True

    asyncio.run(recover())


# Concurrent Deletion Test
def test_deleted_document_rejects_stale_result(
    client,
    test_session_factory,
    isolated_queue,
    local_settings,
    fake_tokenizer,
    pdf_bytes,
):

    headers = register_user(client)

    response = upload_pdf(
        client,
        headers,
        pdf_bytes,
    )

    assert response.status_code == 202

    document_id = response.json()["id"]

    claim = asyncio.run(
        claim_next(
            test_session_factory,
            local_settings,
        )
    )

    assert claim is not None

    response = client.delete(
        f"/api/v1/documents/{document_id}",
        headers=headers,
    )

    assert response.status_code == 202

    # The parser might still finish its work.
    storage = build_storage()

    drafts = prepare_document(
        claim,
        storage,
        fake_tokenizer,
        local_settings,
    )

    accepted = asyncio.run(
        complete_claim(
            test_session_factory,
            claim,
            drafts,
            local_settings,
        )
    )

    assert accepted is False

    assert asyncio.run(
        run_once(
            test_session_factory,
            storage,
            fake_tokenizer,
            local_settings,
        )
    )

    response = client.get(
        f"/api/v1/documents/{document_id}",
        headers=headers,
    )

    assert response.status_code == 404


@pytest.fixture
def docx_bytes():

    buffer = io.BytesIO()

    document = WordDocument()

    document.add_heading(
        "Remote Work Policy",
        level=1,
    )

    document.add_paragraph(
        "Employees may work remotely two days per week."
    )

    table = document.add_table(
        rows=2,
        cols=2,
    )

    table.cell(0, 0).text = "Employee Type"
    table.cell(0, 1).text = "Remote Days"

    table.cell(1, 0).text = "Full-time"
    table.cell(1, 1).text = "2"

    document.save(buffer)

    return buffer.getvalue()


def test_docx_upload_and_processing(
    client,
    test_session_factory,
    isolated_queue,
    local_settings,
    fake_tokenizer,
    docx_bytes,
):

    headers = register_user(client)

    response = client.post(
        "/api/v1/documents",
        headers=headers,
        files={
            "file": (
                "remote_work_policy.docx",
                docx_bytes,
                (
                    "application/vnd.openxmlformats-"
                    "officedocument.wordprocessingml.document"
                ),
            )
        },
    )

    assert response.status_code == 202

    document_id = uuid.UUID(
        response.json()["id"]
    )

    assert response.json()["file_type"] == "docx"

    worked = asyncio.run(
        run_once(
            test_session_factory,
            build_storage(),
            fake_tokenizer,
            local_settings,
        )
    )

    assert worked is True

    response = client.get(
        f"/api/v1/documents/{document_id}",
        headers=headers,
    )

    assert response.status_code == 200

    assert response.json()["status"] == "processed"

    assert response.json()["chunk_count"] > 0

    async def read_chunks():

        async with test_session_factory() as session:

            result = await session.scalars(
                select(PreparedChunk)
                .where(
                    PreparedChunk.document_id
                    == document_id
                )
                .order_by(
                    PreparedChunk.chunk_index
                )
            )

            return list(result)

    chunks = asyncio.run(read_chunks())

    assert len(chunks) > 0

    assert all(
        chunk.page_number is None
        for chunk in chunks
    )

    assert chunks[0].section == (
        "Remote Work Policy"
    )

    combined = " ".join(
        chunk.content
        for chunk in chunks
    )

    assert "two days per week" in combined

    assert "Full-time | 2" in combined



def test_worker_retry_limit(
    client,
    test_session_factory,
    isolated_queue,
    local_settings,
    pdf_bytes,
):

    headers = register_user(client)

    response = upload_pdf(
        client,
        headers,
        pdf_bytes,
    )

    assert response.status_code == 202

    document_id = uuid.UUID(
        response.json()["id"]
    )

    async def simulate_failures():

        max_attempts = (
            local_settings.ingestion_max_attempts
        )

        for attempt in range(
            1,
            max_attempts + 1,
        ):

            claim = await claim_next(
                test_session_factory,
                local_settings,
            )

            assert claim is not None

            assert claim.attempts == attempt

            await fail_claim(
                test_session_factory,
                claim,
                local_settings,
                permanent=False,
                error_message="Simulated temporary error",
            )

            async with test_session_factory() as session:

                async with session.begin():

                    document = await session.get(
                        Document,
                        document_id,
                    )

                    if attempt < max_attempts:

                        assert document.status == "pending"

                        assert (
                            document.next_attempt_at
                            > utcnow()
                        )

                        # Advance retry time without sleeping.
                        document.next_attempt_at = (
                            utcnow()
                            - timedelta(seconds=1)
                        )

                    else:

                        assert document.status == "failed"

                        assert document.processing_token is None

                        assert document.lease_until is None

        claim = await claim_next(
            test_session_factory,
            local_settings,
        )

        assert claim is None

    asyncio.run(simulate_failures())