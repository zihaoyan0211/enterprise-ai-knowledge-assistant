import re

from app.rag.generation.context import ContextSource
from app.rag.generation.contracts import AnswerDraft, VerificationDraft
from app.schemas.chat import CitationInfo


class CitationValidationError(ValueError):
    pass


def validate_and_render(draft: AnswerDraft, sources: tuple[ContextSource, ...]
                        ) -> tuple[str, list[CitationInfo]]:
    if draft.status != "answered" or not 1 <= len(draft.claims) <= 8:
        raise CitationValidationError("Invalid claim count")
    by_id = {source.source_id: source.hit for source in sources}
    citations: list[CitationInfo] = []
    numbers: dict[tuple[str, str], int] = {}
    lines: list[str] = []
    for claim in draft.claims:
        text = claim.text.strip()
        if (not text or len(text) > 1000 or re.search(r"\[\d+\]", text)
                or not 1 <= len(claim.evidence) <= 4):
            raise CitationValidationError("Invalid claim")
        claim_numbers: list[int] = []
        for ref in claim.evidence:
            hit = by_id.get(ref.source_id)
            quote = ref.quote
            if hit is None or not 12 <= len(quote.strip()) <= 1000:
                raise CitationValidationError("Unknown source or invalid quote")
            offset = hit.content.find(quote)
            if offset < 0:
                raise CitationValidationError("Quote not present in the source")
            key = (ref.source_id, quote)
            if key not in numbers:
                number = len(citations) + 1
                numbers[key] = number
                citations.append(CitationInfo(
                    number=number, chunk_id=hit.chunk_id,
                    document_id=hit.document_id, filename=hit.filename,
                    chunk_index=hit.chunk_index, page_number=hit.page_number,
                    section=hit.section, quote=quote, start_offset=offset,
                    end_offset=offset + len(quote),
                ))
            if numbers[key] not in claim_numbers:
                claim_numbers.append(numbers[key])
        markers = " ".join(f"[{n}]" for n in claim_numbers)
        lines.append(f"{text} {markers}")
    return "\n".join(lines), citations


def all_claims_supported(verification: VerificationDraft, count: int) -> bool:
    ids = [v.claim_id for v in verification.verdicts]
    return (
        verification.answers_question
        and len(ids) == count
        and set(ids) == set(range(1, count + 1))
        and all(v.supported for v in verification.verdicts)
    )
