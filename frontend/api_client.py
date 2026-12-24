import json
import os
from collections.abc import Iterable
from typing import Any

import httpx


class APIError(RuntimeError):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def parse_sse(lines: Iterable[str]):
    """SSE parser: records separated by blank line, multi-line data joined."""
    event, data = "message", []
    for line in lines:
        if not line:
            if data:
                try:
                    value = json.loads("\n".join(data))
                except ValueError:
                    raise APIError(502, "Invalid streaming response") from None
                if not isinstance(value, dict):
                    raise APIError(502, "Invalid streaming response")
                yield event, value
            event, data = "message", []
        elif line.startswith(":"):
            continue
        else:
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                event = value
            elif field == "data":
                data.append(value)
    # An incomplete frame is ignored; stream_turn requires a final event.


class APIClient:
    def __init__(self, token="", base_url=None, transport=None):
        self.base_url = (base_url or os.getenv("BACKEND_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.token, self.transport = token, transport

    def _client(self):
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        # Heartbeats arrive every 10 sec. Long timeout also covers local warmup.
        return httpx.Client(base_url=self.base_url, headers=headers,
                            timeout=httpx.Timeout(220.0, connect=5.0),
                            transport=self.transport, follow_redirects=False)

    @staticmethod
    def _check(response):
        if not 200 <= response.status_code < 300:
            status = response.status_code
            detail = {401:"Session expired. Please log in again.", 404:"Item not found.",
                      409:"Conversation changed. Refresh and retry the same turn.",
                      413:"File too large.", 415:"Unsupported file type.",
                      422:"Invalid input.", 503:"AI service temporarily unavailable."}
            raise APIError(status, detail.get(status,"Request failed."))

    def request(self, method, path, **kwargs):
        try:
            with self._client() as client:
                response = client.request(method, "/api/v1"+path, **kwargs)
                self._check(response)
                return None if response.status_code == 204 or not response.content else response.json()
        except httpx.RequestError:
            raise APIError(503, "Cannot reach the API. Check that FastAPI is running.") from None
        except ValueError:
            raise APIError(502, "Invalid API response.") from None

    def register(self, email, password):
        return self.request("POST", "/auth/register", json={"email":email,"password":password})

    def login(self, email, password):
        return self.request("POST", "/auth/login", data={"username":email,"password":password})["access_token"]

    def conversations(self):
        return self.request("GET", "/conversations", params={"limit":100})

    def create_conversation(self, title="New conversation"):
        return self.request("POST", "/conversations", json={"title":title})

    def rename_conversation(self, cid, title):
        return self.request("PATCH", f"/conversations/{cid}", json={"title":title})

    def delete_conversation(self, cid):
        return self.request("DELETE", f"/conversations/{cid}")

    def history(self, cid, before=None):
        params = {"limit":20}
        if before is not None:
            params["before"] = before
        return self.request("GET", f"/conversations/{cid}/messages", params=params)

    def documents(self):
        body = self.request("GET", "/documents")
        return body if isinstance(body,list) else body.get("items", body.get("documents", []))

    def upload(self, filename, data, mime):
        return self.request("POST", "/documents", files={"file":(filename,data,mime)})

    def delete_document(self, doc_id):
        return self.request("DELETE", f"/documents/{doc_id}")

    def stream_turn(self, cid, payload):
        final = False
        try:
            with self._client() as client, client.stream(
                "POST", f"/api/v1/conversations/{cid}/turns/stream", json=payload,
                headers={"Accept":"text/event-stream"}
            ) as response:
                self._check(response)
                if "text/event-stream" not in response.headers.get("content-type",""):
                    raise APIError(502, "Expected SSE response.")
                for event, value in parse_sse(response.iter_lines()):
                    if event == "error":
                        raise APIError(int(value.get("status", 500)), "Turn failed; refresh and retry.")
                    if event == "final":
                        final = True
                    yield event, value
                    if final:
                        return
        except httpx.RequestError:
            raise APIError(503, "Stream interrupted. Retry the same turn.") from None
        if not final:
            raise APIError(502, "Stream ended before final confirmation. Retry the same turn.")
