from google.genai import types
from pydantic import ValidationError

from app.rag.generation.contracts import (
    Completion, InvalidModelOutput, Messages, ModelRefusal, ProviderUnavailable, T,
)
from app.schemas.chat import TokenUsage


class GoogleGenAILLMClient:
    """Gemini Developer API adapter for the existing LLMClient protocol."""

    def __init__(self, client, model: str, max_output_tokens: int):
        # client is genai.Client(...).aio, NOT the synchronous Client.
        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens

    async def complete(self, messages: Messages, schema: type[T]) -> Completion[T]:
        # Keep the original system/user trust boundary. Only translate roles.
        system = "\n\n".join(
            msg["content"] for msg in messages if msg["role"] == "system"
        )
        contents = [
            types.Content(
                role="model" if msg["role"] == "assistant" else msg["role"],
                parts=[types.Part.from_text(text=msg["content"])],
            )
            for msg in messages if msg["role"] != "system"
        ]
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
            max_output_tokens=self.max_output_tokens,
        )
        try:
            response = await self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
        except ValidationError:
            raise InvalidModelOutput("Response did not match schema") from None
        except Exception:
            # Narrow provider boundary: covers API and SDK transport errors;
            # never leak credentials, prompts, or provider response bodies.
            raise ProviderUnavailable("LLM provider request failed") from None

        feedback = response.prompt_feedback
        if feedback and feedback.block_reason not in (
            None, "", "BLOCKED_REASON_UNSPECIFIED",
        ):
            raise ModelRefusal("LLM refused the request")

        candidates = response.candidates or []
        if len(candidates) != 1:
            raise InvalidModelOutput("Expected one structured candidate")

        reason = candidates[0].finish_reason
        if reason in {
            "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT",
            "SPII", "IMAGE_SAFETY", "MODEL_ARMOR",
        }:
            raise ModelRefusal("LLM refused the request")

        if reason != "STOP":
            # Includes MAX_TOKENS: never publish partial JSON.
            raise ProviderUnavailable("LLM response did not complete")

        try:
            if not response.text:
                raise InvalidModelOutput("No structured output")
            parsed = schema.model_validate_json(response.text)
        except (ValidationError, ValueError, TypeError):
            raise InvalidModelOutput("No validated structured output") from None

        usage = response.usage_metadata
        # Include thinking tokens in output usage without changing TokenUsage.
        return Completion(parsed, TokenUsage(
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=((usage.candidates_token_count or 0)
                           + (usage.thoughts_token_count or 0)) if usage else 0,
            calls=1,
        ))
