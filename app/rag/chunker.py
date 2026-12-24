from app.rag.cleaner import clean_text
from app.rag.types import (
    ParsedBlock,
    ChunkDraft,
    ProcessingError,
)


class TokenChunker:

    MODEL_MAX_TOKENS = 512

    def __init__(
        self,
        tokenizer,
        chunk_size: int = 350,
        chunk_overlap: int = 50,
    ):

        if not tokenizer.is_fast:
            raise ValueError(
                "Fast tokenizer is required"
            )

        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError(
                "Invalid chunk overlap"
            )

        special_tokens = (
            tokenizer.num_special_tokens_to_add(
                pair=False
            )
        )

        model_limit = min(
            self.MODEL_MAX_TOKENS,
            tokenizer.model_max_length,
        )

        if chunk_size + special_tokens > model_limit:

            raise ValueError(
                "Chunk size exceeds model input limit"
            )

        self.tokenizer = tokenizer

        self.chunk_size = chunk_size

        self.chunk_overlap = chunk_overlap

    def count_tokens(
        self,
        text: str,
    ) -> int:

        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )

        return len(encoded["input_ids"])

    def split(
        self,
        blocks: list[ParsedBlock],
    ) -> list[ChunkDraft]:

        chunks = []

        for block in blocks:

            content = clean_text(block.content)

            if not content:
                continue

            encoded = self.tokenizer(
                content,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
                verbose=False,
            )

            offsets = encoded["offset_mapping"]

            total_tokens = len(offsets)

            start = 0

            while start < total_tokens:

                end = min(
                    start + self.chunk_size,
                    total_tokens
                )

                # Re-tokenize the actual substring to guard
                # against changed subword boundaries
                while end > start:

                    char_start = offsets[start][0]

                    char_end = offsets[end - 1][1]

                    raw = content[char_start:char_end]

                    piece = raw.strip()

                    token_count = self.count_tokens(piece)

                    if token_count <= self.chunk_size:
                        break

                    end -= 1

                if end <= start:
                    raise ProcessingError(
                        "Unable to split token window"
                    )

                if piece and token_count:

                    left_trim = (
                        len(raw) - len(raw.lstrip())
                    )

                    actual_start = char_start + left_trim

                    chunks.append(
                        ChunkDraft(
                            chunk_index=len(chunks),
                            content=piece,
                            token_count=token_count,
                            page_number=block.page_number,
                            section=block.section,
                            metadata={
                                **block.metadata,
                                "char_start": actual_start,
                                "char_end": (
                                    actual_start + len(piece)
                                ),
                                "token_start": start,
                                "token_end": end,
                                "chunker": "token_window_v1",
                            },
                        )
                    )

                if end == total_tokens:
                    break

                start = max(
                    start + 1,
                    end - self.chunk_overlap,
                )

        if not chunks:
            raise ProcessingError(
                "Document produced no usable chunks"
            )

        return chunks