import pymupdf
import pytest

from docx import Document as WordDocument

from app.rag.parser import DocumentParser
from app.rag.cleaner import clean_text
from app.rag.chunker import TokenChunker

from app.rag.types import (
    ParsedBlock,
    ProcessingError,
)


def test_clean_text():

    content = "Hello   AI\r\n\r\n\r\nWorld\x00"

    assert clean_text(content) == (
        "Hello AI\n\nWorld"
    )


def test_cleaner_preserves_meaning():

    content = "Employees are NOT eligible for $500."

    assert clean_text(content) == content


def test_parse_pdf(tmp_path):

    path = tmp_path / "handbook.pdf"

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Employees receive annual leave.",
        )

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Remote work requires manager approval.",
        )

        pdf.save(str(path))

    blocks = DocumentParser().parse(
        path,
        "pdf",
    )

    assert len(blocks) == 2

    assert blocks[0].page_number == 1

    assert blocks[1].page_number == 2

    assert "annual leave" in blocks[0].content


def test_parse_docx(tmp_path):

    path = tmp_path / "policy.docx"

    document = WordDocument()

    document.add_heading(
        "Annual Leave",
        level=1,
    )

    document.add_paragraph(
        "Employees receive 15 days."
    )

    table = document.add_table(
        rows=1,
        cols=2,
    )

    table.cell(0, 0).text = "Full-time"

    table.cell(0, 1).text = "15 days"

    document.save(path)

    blocks = DocumentParser().parse(
        path,
        "docx",
    )

    assert len(blocks) == 1

    assert blocks[0].section == "Annual Leave"

    assert blocks[0].page_number is None

    assert "Full-time | 15 days" in blocks[0].content


def test_empty_pdf_rejected(tmp_path):

    path = tmp_path / "empty.pdf"

    with pymupdf.open() as pdf:

        pdf.new_page()

        pdf.save(str(path))

    with pytest.raises(ProcessingError):

        DocumentParser().parse(
            path,
            "pdf",
        )


def test_chunk_size_and_overlap(fake_tokenizer):

    chunker = TokenChunker(
        tokenizer=fake_tokenizer,
        chunk_size=5,
        chunk_overlap=2,
    )

    blocks = [
        ParsedBlock(
            content="a b c d e f g h i j",
            page_number=3,
        )
    ]

    chunks = chunker.split(blocks)

    assert len(chunks) == 3

    assert chunks[0].content == "a b c d e"

    assert chunks[1].content == "d e f g h"

    assert chunks[2].content == "g h i j"

    assert all(
        chunk.token_count <= 5
        for chunk in chunks
    )

    assert all(
        chunk.page_number == 3
        for chunk in chunks
    )


def test_page_metadata_preserved(fake_tokenizer):

    chunker = TokenChunker(
        tokenizer=fake_tokenizer,
        chunk_size=10,
        chunk_overlap=2,
    )

    chunks = chunker.split([
        ParsedBlock(
            content="Page one text",
            page_number=1,
        ),
        ParsedBlock(
            content="Page two text",
            page_number=2,
        ),
    ])

    assert len(chunks) == 2

    assert chunks[0].page_number == 1

    assert chunks[1].page_number == 2

    assert [c.chunk_index for c in chunks] == [0, 1]


def test_invalid_overlap(fake_tokenizer):

    with pytest.raises(ValueError):

        TokenChunker(
            tokenizer=fake_tokenizer,
            chunk_size=20,
            chunk_overlap=20,
        )


def test_model_context_limit(fake_tokenizer):

    with pytest.raises(ValueError):

        TokenChunker(
            tokenizer=fake_tokenizer,
            chunk_size=512,
            chunk_overlap=50,
        )


def test_empty_text_rejected(fake_tokenizer):

    chunker = TokenChunker(fake_tokenizer)

    with pytest.raises(ProcessingError):

        chunker.split([
            ParsedBlock(content="   ")
        ])