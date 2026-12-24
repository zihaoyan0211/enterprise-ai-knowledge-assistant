import re
import unicodedata

from sqlalchemy.util.cython import char


def clean_text(text: str) -> str:

    # Normalize Unicode without aggressive rewriting
    text = unicodedata.normalize("NFC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove unsupported control characters
    text = "".join(
        char
        for char in text
        if (
            unicodedata.category(char) != "Cc"
            or char in {"\n", "\t"}
        )
    )

    # Normalize horizontal whitespace
    text = re.sub(r"[ \t\u00a0]+", " ", text)

    # Remove trailing and leading spaces per line
    text = "\n".join(
        line.strip()
        for line in text.split("\n")
    )

    # Preserve paragraph boundaries
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()