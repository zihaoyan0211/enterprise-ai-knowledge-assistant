import hashlib
import io
import zipfile

import pytest

from app.storage.local import (
    LocalStorage,
    UploadRejected,
)


@pytest.fixture
def storage(tmp_path):

    return LocalStorage(
        root=tmp_path,
        max_bytes=1024,
        max_docx_uncompressed_bytes=4096,
    )


def test_save_and_checksum(storage):

    content = b"%PDF-1.4\nunit-test-content"

    result = storage.save(
        "sample.pdf",
        io.BytesIO(content),
    )

    path = storage.resolve_key(
        result.storage_key
    )

    assert path.read_bytes() == content

    assert result.checksum == (
        hashlib.sha256(content).hexdigest()
    )

    assert result.file_size == len(content)

    assert result.filename == "sample.pdf"

    assert result.storage_key != result.filename


def test_same_filename_does_not_overwrite(storage):

    first = storage.save(
        "sample.pdf",
        io.BytesIO(b"%PDF-1.4\nfirst"),
    )

    second = storage.save(
        "sample.pdf",
        io.BytesIO(b"%PDF-1.4\nsecond"),
    )

    assert first.storage_key != second.storage_key

    assert storage.resolve_key(
        first.storage_key
    ).exists()


@pytest.mark.parametrize(
    "filename, content, expected_status",
    [
        ("sample.exe", b"content", 415),
        ("sample.pdf", b"not a pdf", 415),
        ("sample.docx", b"not a zip", 415),
        ("../sample.pdf", b"%PDF-1.4", 400),
        ("sample.pdf", b"", 400),
        ("huge.pdf", b"%PDF-" + b"a" * 1024, 413),
    ],
)
def test_reject_invalid_upload(
    storage,
    filename,
    content,
    expected_status,
):

    with pytest.raises(UploadRejected) as exc:

        storage.save(
            filename,
            io.BytesIO(content),
        )

    assert exc.value.status_code == expected_status

    assert list(storage.root.iterdir()) == []


def test_reject_large_expanded_docs(storage):

    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:

        archive.writestr(
            "[Content_Types].xml",
            "<Types/>",
        )

        archive.writestr(
            "_rels/.rels",
            "<Relationships>",
        )

        archive.writestr(
            "word/document.xml",
            "a" * 5000
        )

    buffer.seek(0)

    with pytest.raises(UploadRejected) as exc:

        storage.save(
            "sample.docx",
            buffer,
        )

    assert exc.value.status_code == 413


def test_delete_is_idempotent(storage):

    result = storage.save(
        "sample.pdf",
        io.BytesIO(b"%PDF-1.4\nsample"),
    )

    storage.delete(result.storage_key)

    storage.delete(result.storage_key)

    assert not storage.resolve_key(
        result.storage_key
    ).exists()


def test_reject_invalid_storage_key(storage):

    with pytest.raises(ValueError):

        storage.delete("../important.pdf")