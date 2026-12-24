import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

from google import genai
from google.genai import types
# The SDK version used for verification (3.12.0) uses httpx2.
# Older google-genai versions used httpx.
try:
    import httpx2 as httpx
except ImportError:
    import httpx

from app.rag.generation.contracts import (
    AnswerDraft, InvalidModelOutput, ModelRefusal, ProviderUnavailable,
    VerificationDraft,
)
from app.rag.generation.google_genai_client import GoogleGenAILLMClient
from app.rag.generation.prompts import generation_messages, verification_messages


def response(text=None, finish="STOP", blocked=None):
    return types.GenerateContentResponse(
        candidates=[] if blocked else [
            types.Candidate(
                finish_reason=finish,
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=text)] if text is not None else [],
                ),
            )
        ],
        prompt_feedback=(
            types.GenerateContentResponsePromptFeedback(block_reason=blocked)
            if blocked else None
        ),
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=20, candidates_token_count=5, thoughts_token_count=3,
        ),
    )


class TestGoogleGenAIAdapter(unittest.IsolatedAsyncioTestCase):
    def adapter(self, result):
        generate = AsyncMock(return_value=result)
        client = NS(models=NS(generate_content=generate))
        return GoogleGenAILLMClient(client, "fake-model", 100), generate

    async def test_parse_schema_roles_and_usage(self):
        draft = AnswerDraft(status="insufficient_evidence", claims=[])
        adapter, generate = self.adapter(response(draft.model_dump_json()))
        messages = generation_messages("Question?", [])
        result = await adapter.complete(messages, AnswerDraft)
        self.assertEqual(result.value, draft)
        self.assertEqual(result.usage.input_tokens, 20)
        self.assertEqual(result.usage.output_tokens, 8)
        self.assertEqual(result.usage.calls, 1)
        kwargs = generate.call_args.kwargs
        config = kwargs["config"]
        self.assertEqual(config.response_mime_type, "application/json")
        self.assertEqual(config.response_json_schema, AnswerDraft.model_json_schema())
        self.assertEqual(config.system_instruction, messages[0]["content"])
        self.assertEqual(kwargs["contents"][0].role, "user")
        self.assertEqual(kwargs["contents"][0].parts[0].text, messages[1]["content"])

    async def test_verifier_uses_same_interface(self):
        draft = VerificationDraft(answers_question=True, verdicts=[])
        adapter, _ = self.adapter(response(draft.model_dump_json()))
        result = await adapter.complete(verification_messages("Q", [], []), VerificationDraft)
        self.assertEqual(result.value, draft)

    async def test_incomplete_even_if_json_valid(self):
        adapter, _ = self.adapter(response('{"status":"insufficient_evidence","claims":[]}', "MAX_TOKENS"))
        with self.assertRaises(ProviderUnavailable):
            await adapter.complete([], AnswerDraft)

    async def test_blocked_prompt(self):
        adapter, _ = self.adapter(response(blocked="SAFETY"))
        with self.assertRaises(ModelRefusal):
            await adapter.complete([], AnswerDraft)

    async def test_candidate_refusal(self):
        adapter, _ = self.adapter(response(finish="SAFETY"))
        with self.assertRaises(ModelRefusal):
            await adapter.complete([], AnswerDraft)

    async def test_invalid_json_and_extra_fields(self):
        for text in ["not json", '{"status":"insufficient_evidence","claims":[],"invented":true}', None]:
            with self.subTest(text=text):
                adapter, _ = self.adapter(response(text))
                with self.assertRaises(InvalidModelOutput):
                    await adapter.complete([], AnswerDraft)

    async def test_network_error_is_sanitized(self):
        adapter, generate = self.adapter(None)
        generate.side_effect = TimeoutError("sensitive provider details")
        with self.assertRaisesRegex(ProviderUnavailable, "^LLM provider request failed$"):
            await adapter.complete([], AnswerDraft)

    async def test_sdk_serialization_without_network(self):
        # Real SDK + mock HTTP transport: check the actual wire payload.
        captured = []

        def handle(request):
            captured.append(json.loads(request.content))
            return httpx.Response(200, json={
                "candidates": [{
                    "content": {"role": "model", "parts": [
                        {"text": '{"status":"insufficient_evidence","claims":[]}'}
                    ]},
                    "finishReason": "STOP",
                }],
                "usageMetadata": {"promptTokenCount": 20,
                                  "candidatesTokenCount": 5,
                                  "thoughtsTokenCount": 3},
            })

        async with genai.Client(
            vertexai=False, api_key="fake-local-test-key",
            http_options=types.HttpOptions(
                client_args={"trust_env": False},
                async_client_args={"transport": httpx.MockTransport(handle), "trust_env": False},
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        ).aio as client:
            adapter = GoogleGenAILLMClient(client, "fake-model", 100)
            result = await adapter.complete(generation_messages("Question?", []), AnswerDraft)

        self.assertEqual(result.value.status, "insufficient_evidence")
        body = captured[0]
        self.assertIn("systemInstruction", body)
        self.assertEqual(body["contents"][0]["role"], "user")
        self.assertEqual(body["generationConfig"]["responseMimeType"], "application/json")
        self.assertIn("claims", body["generationConfig"]["responseJsonSchema"]["properties"])
