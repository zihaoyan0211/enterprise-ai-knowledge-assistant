import hashlib
import os
import re
import tempfile
import uuid
import zipfile

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException


class UploadRejected(Exception):

    def __init__(
        self,
        message: str,
        status_code: int = 400,
    ):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class StoredFile:

    filename: str
    storage_key: str
    file_type: str
    file_size: int
    checksum: str


class LocalStorage:

    ALLOWED_EXTENSIONS = {".pdf", ".docx"}

    BLOCK_SIZE = 1024 * 1024

    KEY_PATTERN = re.compile(
        r"[0-9a-f]{32}\.(pdf|docx)"
    )

    def __init__(
        self,
        root: str | Path,
        max_bytes: int,
        max_docx_uncompressed_bytes: int
    ):

        self.root = Path(root).resolve()

        self.root.mkdir(
            parents=True,
            exist_ok=True,
            mode=0o700,
        )

        self.max_bytes = max_bytes

        self.max_docx_uncompressed_bytes = (
            max_docx_uncompressed_bytes
        )

    def resolve_key(
        self,
        storage_key: str,
    ) -> Path:

        if not self.KEY_PATTERN.fullmatch(storage_key):
            raise ValueError("Invalid storage key")

        path = self.root / storage_key

        if path.is_symlink():
            raise ValueError("Symbolic link is not allowed")

        return path

    def _validate_filename(
        self,
        filename: str,
    ) -> tuple[str, str]:

        if (
            not filename
            or len(filename) > 255
            or "/" in filename
            or "\\" in filename
            or any(ord(c) < 32 for c in filename)
        ):
            raise UploadRejected("Invalid filename")

        extension = Path(filename).suffix.lower()

        if extension not in self.ALLOWED_EXTENSIONS:
            raise UploadRejected(
                "Only PDF and DOCX are supported",
                status_code=415,
            )

        return filename, extension

    def _validate_content(
        self,
        path: Path,
        extension: str,
    ) -> None:

        if extension == ".pdf":

            with path.open("rb") as file:
                header = file.read(5)

            if header != b"%PDF-":
                raise UploadRejected(
                    "Invalid PDF signature",
                    status_code=415,
                )

            return

        try:

            with zipfile.ZipFile(path) as archive:

                entries = archive.infolist()

                if len(entries) > 5000:
                    raise UploadRejected(
                        "Too many DOCX archive entries"
                    )

                names = [entry.filename for entry in entries]

                if len(names) != len(set(names)):
                    raise UploadRejected(
                        "Duplicate DOCX archive entries"
                    )

                total_size = sum(
                    entry.file_size
                    for entry in entries
                )

                if total_size > (
                    self.max_docx_uncompressed_bytes
                ):
                    raise UploadRejected(
                        "DOCX expanded size is too large",
                        status_code=413,
                    )

                if any(
                    entry.flag_bits & 0x1
                    for entry in entries
                ):
                    raise UploadRejected(
                        "Encrypted DOCX is not supported"
                    )

                required = {
                    "[Content_Types].xml",
                    "_rels/.rels",
                    "word/document.xml",
                }

                if not required.issubset(names):
                    raise UploadRejected(
                        "Invalid DOCX structure",
                        status_code=415,
                    )

                if any(
                    name.lower().endswith("vbaproject.bin")
                    for name in names
                ):
                    raise UploadRejected(
                        "Macro-enabled documents are not supported"
                    )

                self._validate_docx_payload(archive)

        except (
            zipfile.BadZipFile,
            RuntimeError,
            NotImplementedError,
            EOFError,
        ) as exc:

            raise UploadRejected(
                "Invalid or unsupported DOCX archive",
                status_code=415,
            ) from exc


    def _validate_docx_payload(
        self,
        archive: zipfile.ZipFile,
    ) -> None:

        total = 0

        for entry in archive.infolist():

            if entry.is_dir():
                continue

            with archive.open(entry) as source:

                while block := source.read(self.BLOCK_SIZE):

                    total += len(block)

                    if total > (
                            self.max_docx_uncompressed_bytes
                    ):
                        raise UploadRejected(
                            "DOCX expanded size is too large",
                            status_code=413,
                        )

        # Validate the actual Office document type.
        try:

            content_types = archive.read(
                "[Content_Types].xml"
            )

            root = ElementTree.fromstring(
                content_types
            )

        except (
                ElementTree.ParseError,
                DefusedXmlException,
                KeyError,
        ) as exc:

            raise UploadRejected(
                "Invalid DOCX content types",
                status_code=415,
            ) from exc

        expected = (
            "application/vnd.openxmlformats-officedocument"
            ".wordprocessingml.document.main+xml"
        )

        valid = any(
            element.attrib.get("PartName")
            == "/word/document.xml"
            and element.attrib.get("ContentType")
            == expected
            for element in root
        )

        if not valid:
            raise UploadRejected(
                "Invalid Word document type",
                status_code=415,
            )


    def save(
        self,
        original_filename: str,
        source: BinaryIO,
    ) -> StoredFile:

        filename, extension = self._validate_filename(
            original_filename
        )

        storage_key = (
            f"{uuid.uuid4().hex}{extension}"
        )

        final_path = self.resolve_key(storage_key)

        hasher = hashlib.sha256()
        total_size = 0

        fd, temp_name = tempfile.mkstemp(
            prefix=".upload-",
            dir=self.root,
        )

        temp_path = Path(temp_name)

        try:

            with os.fdopen(fd, "wb") as output:

                while block := source.read(self.BLOCK_SIZE):

                    total_size += len(block)

                    if total_size > self.max_bytes:

                        raise UploadRejected(
                            "Uploaded file is too large",
                            status_code=413,
                        )

                    hasher.update(block)
                    output.write(block)

                output.flush()
                os.fsync(output.fileno())

            if total_size == 0:
                raise UploadRejected("File is empty")

            self._validate_content(
                temp_path,
                extension,
            )

            os.replace(
                temp_path,
                final_path
            )

            return StoredFile(
                filename=filename,
                storage_key=storage_key,
                file_type=extension.lstrip("."),
                file_size=total_size,
                checksum=hasher.hexdigest(),
            )

        finally:

            temp_path.unlink(missing_ok=True)

    def delete(
        self,
        storage_key: str,
    ) -> None:

        path = self.resolve_key(storage_key)

        path.unlink(missing_ok=True)