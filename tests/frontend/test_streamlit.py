"""Actual Streamlit AppTest, mock HTTP boundary; no live API/key."""
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from streamlit.testing.v1 import AppTest
from frontend import api_client

APP = Path(__file__).resolve().parents[2] / "frontend" / "streamlit_app.py"
# In the merged project, tests/frontend/test_streamlit.py parents[2] is repo root.
CID = str(uuid4())
DID = str(uuid4())


@pytest.fixture
def backend(monkeypatch):
    state=SimpleNamespace(conversations=[], turns=[], docs=[], registrations=[],
                          calls=[], fail=False, uploads=[], deletes=[])
    class FakeAPI:
        def __init__(self,token=""):
            self.token=token
        def login(self,email,password):
            assert email and password
            return "fake-token"
        def register(self,email,password):
            state.registrations.append(email)
        def conversations(self):
            assert self.token=="fake-token"
            return state.conversations
        def create_conversation(self,title="New conversation"):
            conn={"id":CID,"title":title,"revision":0}
            state.conversations.append(conn)
            return conn
        def rename_conversation(self,cid,title):
            state.conversations[0]["title"]=title
        def delete_conversation(self,cid):
            state.conversations.clear(); state.turns.clear()
        def history(self,cid,before=None):
            return {"revision":len(state.turns),"items":list(state.turns),"next_before":None}
        def documents(self):
            return state.docs
        def upload(self,name,data,mime):
            state.uploads.append((name,data,mime))
            state.docs.append({"id":DID,"filename":name,"status":"pending"})
        def delete_document(self,did):
            state.deletes.append(did)
            state.docs.clear()
        def stream_turn(self,cid,payload):
            state.calls.append(payload.copy())
            if state.fail:
                raise api_client.APIError(503,"Interrupted")
            yield "progress", {"stage":"retrieve"}
            yield "delta", {"text":"15 vacation days [1]"}
            turn={"client_turn_id":payload["client_turn_id"],"ordinal":len(state.turns)+1,
                  "user":{"content":payload["question"]},
                  "assistant":{"content":"15 vacation days [1]"},
                  "agent":{"retrieval_rounds":1,"tool_calls":2,"latency_ms":100,
                           "chat":{"citations":[{"number":1,"filename":"handbook.pdf",
                                                "page_number":1,"chunk_index":0,
                                                "quote":"15 vacation days"}]}}}
            state.turns.append(turn)
            yield "final", turn
    monkeypatch.setattr(api_client,"APIClient",FakeAPI)
    return state


def button(at,label):
    return next(w for w in at.button if w.label==label)


def signed_in():
    at=AppTest.from_file(str(APP),default_timeout=10)
    at.run()
    at.text_input(key="login_email").set_value("test@example.com")
    at.text_input(key="login_password").set_value("secret-password")
    button(at,"Sign in").click().run()
    assert not at.exception
    return at


def test_login_and_logout(backend):
    at=signed_in()
    assert at.session_state["token"]=="fake-token"
    button(at,"Sign out").click().run()
    assert not at.exception and at.session_state["token"]==""
    assert at.session_state["conversation_id"] is None


def test_register(backend):
    at=AppTest.from_file(str(APP)).run()
    at.text_input(key="reg_email").set_value("new@example.com")
    at.text_input(key="reg_password").set_value("secret-password")
    button(at,"Create account").click().run()
    assert backend.registrations==["new@example.com"]
    assert any("Account created" in x.value for x in at.success)


def test_chat_and_citations(backend):
    at=signed_in()
    button(at,"New conversation").click().run()
    assert not at.exception and at.chat_input
    at.chat_input[0].set_value("Vacation?").run()
    assert not at.exception
    assert len(backend.turns)==1
    assert any("15 vacation days" in x.value for x in at.text)
    assert any(x.label=="Sources (1)" for x in at.expander)


def test_retries_reuse_id(backend):
    at=signed_in()
    button(at,"New conversation").click().run()
    backend.fail=True
    at.chat_input[0].set_value("Vacation?").run()
    assert not at.exception and at.session_state["pending"]
    backend.fail=False
    button(at,"Retry turn").click().run()
    assert not at.exception and at.session_state["pending"] is None
    assert len(backend.calls)==2
    assert backend.calls[0]["client_turn_id"]==backend.calls[1]["client_turn_id"]


def test_document_display_and_delete(backend):
    backend.docs=[{"id":DID,"filename":"handbook.pdf","status":"ready"}]
    at=signed_in()
    assert any("handbook.pdf" in x.value for x in at.text)
    at.checkbox(key=f"confirm_doc_{DID}").check().run()
    button(at,"Delete document").click().run()
    assert backend.deletes==[DID] and not at.exception
