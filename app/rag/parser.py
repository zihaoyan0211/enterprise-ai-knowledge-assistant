from pathlib import Path

import pymupdf

from docx import Document as WordDocument
from docx.text.paragraph import Paragraph
from docx.table import Table

from app.rag.types import (
    ParsedBlock,
    ProcessingError,
)


class DocumentParser:

    def __init__(
        self,
        max_pdf_pages: int = 500,
        max_document_chars: int = 2_000_000,
    ):

        self.max_pdf_pages = max_pdf_pages

        self.max_document_chars = max_document_chars

    def parse(
        self,
        path: Path,
        file_type: str,
    ) -> list[ParsedBlock]:

        if file_type == "pdf":

            return self.parse_pdf(path)

        if file_type == "docx":

            return self.parse_docx(path)

        raise ProcessingError(
            "Unsupported document type"
        )

    def parse_pdf(
        self,
        path: Path,
    ) -> list[ParsedBlock]:

        blocks = []

        char_count = 0

        with pymupdf.open(str(path)) as document:

            if document.needs_pass:

                raise ProcessingError(
                    "Password-protected PDF is not supported"
                )

            if document.page_count > self.max_pdf_pages:

                raise ProcessingError(
                    "PDF exceeds maximum page limit"
                )

            for index, page in enumerate(document):

                content = page.get_text(
                    "text",
                    sort=True,
                )

                char_count += len(content)

                if char_count > self.max_document_chars:

                    raise ProcessingError(
                        "Document text exceeds maximum size"
                    )

                if not content.strip():
                    continue

                blocks.append(
                    ParsedBlock(
                        content=content,
                        page_number=index + 1,
                        metadata={
                            "parser": "pymupdf",
                            "source_type": "pdf",
                            "block_index": index
                        },
                    )
                )

        if not blocks:

            raise ProcessingError(
                "No extractable PDF text: OCR may be required"
            )

        return blocks

    def parse_docx(
        self,
        path: Path,
    ) -> list[ParsedBlock]:

        document = WordDocument(str(path))

        blocks = []

        buffer = []

        section = None

        char_count = 0

        def flush():

            if not buffer:
                return

            content = "\n\n".join(buffer)

            if content.strip():

                blocks.append(
                    ParsedBlock(
                        content=content,
                        section=section,
                        page_number=None,
                        metadata={
                            "parser": "python-docx",
                            "source_type": "docx",
                            "block_index": len(blocks)
                        },
                    )
                )

            buffer.clear()

        def append_text(content: str):

            nonlocal char_count

            if not content.strip():
                return

            char_count += len(content) + 2

            if char_count > self.max_document_chars:

                raise ProcessingError(
                    "Document text exceeds maximum size"
                )

            buffer.append(content)

        for item in document.iter_inner_content():

            if isinstance(item, Paragraph):

                content = item.text.strip()

                if not content:
                    continue

                style_name = (
                    item.style.name
                    if item.style
                    else ""
                )

                if style_name.startswith("Heading"):

                    flush()

                    section = content

                append_text(content)

            elif isinstance(item, Table):

                for row in item.rows:

                    cells = [
                        cell.text.strip()
                        for cell in row.cells
                    ]

                    append_text(
                        " | ".join(cells)
                    )

        flush()

        if not blocks:

            raise ProcessingError(
                "No extractable DOCX text"
            )

        return blocks