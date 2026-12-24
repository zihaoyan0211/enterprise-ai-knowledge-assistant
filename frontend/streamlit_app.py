"""Run: python -m streamlit run frontend/streamlit_app.py"""
from uuid import uuid4

import streamlit as st

from frontend.api_client import APIClient, APIError

st.set_page_config(page_title="Enterprise Knowledge Assistant", page_icon="📚", layout="wide")

for key, value in {"token":"", "conversation_id":None, "pending":None,
                   "history_before":None, "notice":""}.items():
    if key not in st.session_state:
        st.session_state[key] = value


def logout():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()


def show_error(exc):
    if exc.status == 401:
        logout()
    st.error(exc.detail)


def login_panel():
    st.title("Enterprise Knowledge Assistant")
    st.caption("Ask questions across your authorized enterprise documents.")
    login_tab, register_tab = st.tabs(["Sign in","Create account"])
    with login_tab, st.form("login"):
        email = st.text_input("Email", key="login_email")
        password = st.text_input("Password", type="password", key="login_password")
        if st.form_submit_button("Sign in", type="primary"):
            try:
                st.session_state.token = APIClient().login(email, password)
                st.rerun()
            except APIError as exc:
                st.error(exc.detail)
    with register_tab, st.form("register"):
        email = st.text_input("Email", key="reg_email")
        password = st.text_input("Password", type="password", key="reg_password")
        if st.form_submit_button("Create account"):
            try:
                APIClient().register(email,password)
                st.success("Account created. Sign in to continue.")
            except APIError as exc:
                st.error(exc.detail)


def show_citations(citations):
    if citations:
        with st.expander(f"Sources ({len(citations)})"):
            for cite in citations:
                page = f" · Page {cite['page_number']}" if cite.get("page_number") is not None else ""
                st.text(f"[{cite['number']}] {cite['filename']}{page} · Chunk {cite['chunk_index']}")
                st.text(cite["quote"])


def show_turn(turn):
    with st.chat_message("user"):
        st.text(turn["user"]["content"])
    with st.chat_message("assistant"):
        st.text(turn["assistant"]["content"])
        if turn.get("redacted"):
            st.caption("Sources no longer available")
        show_citations(turn["agent"]["chat"].get("citations", []))
        meta = turn["agent"]
        st.caption(f"{meta['retrieval_rounds']} retrieval rounds · "
                   f"{meta['tool_calls']} searches · {meta['latency_ms']/1000:.1f}s")


def activate(cid):
    if st.session_state.conversation_id != cid:
        st.session_state.conversation_id = cid
        st.session_state.history_before = None
        # A pending action remains attached to its original conversation.


def documents_panel(api):
    st.subheader("Documents")
    upload = st.file_uploader("Upload PDF or DOCX (25 MB maximum)", type=["pdf","docx"])
    if st.button("Upload document", disabled=upload is None):
        try:
            if upload.size > 25*1024*1024:
                st.error("File exceeds 25 MB.")
            else:
                mime = ("application/pdf" if upload.name.lower().endswith(".pdf") else
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
                api.upload(upload.name, upload.getvalue(), mime)
                st.success("Upload accepted. Processing runs in the backend.")
        except APIError as exc:
            show_error(exc)
    if st.button("Refresh status"):
        st.rerun()
    try:
        docs = api.documents()
    except APIError as exc:
        show_error(exc)
        return
    if not docs:
        st.info("Upload a document to start building your knowledge base.")
    for doc in docs:
        with st.container(border=True):
            st.text(doc["filename"])
            st.caption(str(doc["status"]))
            with st.expander("Manage document"):
                confirm = st.checkbox("Confirm deletion", key=f"confirm_doc_{doc['id']}")
                if st.button("Delete document", key=f"delete_doc_{doc['id']}", disabled=not confirm):
                    try:
                        api.delete_document(doc["id"])
                        st.rerun()
                    except APIError as exc:
                        show_error(exc)


def sidebar(api):
    with st.sidebar:
        st.header("Knowledge workspace")
        if st.button("New conversation", type="primary", use_container_width=True):
            try:
                conv = api.create_conversation()
                activate(conv["id"])
                st.rerun()
            except APIError as exc:
                show_error(exc)
        conversations = api.conversations()
        st.caption("Conversations")
        for conv in conversations:
            active = conv["id"] == st.session_state.conversation_id
            if st.button(conv["title"], key=f"conv_{conv['id']}", type="primary" if active else "secondary",
                         use_container_width=True):
                activate(conv["id"])
                st.rerun()
        if not conversations:
            st.caption("No conversations yet.")
        if st.button("Sign out"):
            logout()
        return conversations


STAGES = {"context":"Preparing conversation context", "classify":"Understanding the question",
          "plan":"Planning search queries", "retrieve":"Searching documents",
          "grade":"Checking evidence", "generate":"Writing and validating answer",
          "abstain":"Insufficient evidence", "finish":"Agent complete", "persist":"Saving conversation",
          "replay":"Recovering saved turn"}


def send_pending(api, pending, revision):
    payload = {"question":pending["question"], "client_turn_id":pending["turn_id"],
               "expected_revision":revision, "top_k":5}
    with st.chat_message("user"):
        st.text(pending["question"])
    with st.chat_message("assistant"):
        progress = st.status("Preparing the request", expanded=True)
        answer_box = st.empty()
        buffer = ""
        try:
            for event, value in api.stream_turn(pending["cid"], payload):
                if event == "progress":
                    stage = STAGES.get(value.get("stage"), "Working")
                    progress.write(stage)
                    progress.update(label=stage)
                elif event == "delta":
                    buffer += value["text"]
                    answer_box.text(buffer)
                elif event == "final":
                    answer_box.text(value["assistant"]["content"])
                    show_citations(value["agent"]["chat"].get("citations",[]))
                    progress.update(label="Saved", state="complete", expanded=False)
                    st.session_state.pending = None
                    st.session_state.notice = ""
                    st.rerun()
        except APIError as exc:
            progress.update(label="Turn interrupted", state="error", expanded=True)
            if exc.status == 401:
                logout()
            st.session_state.notice = exc.detail
            st.rerun()


def chat_panel(api, conversations):
    cid = st.session_state.conversation_id
    selected = next((c for c in conversations if c["id"] == cid), None)
    if selected is None:
        st.info("Create or select a conversation in the sidebar.")
        if st.session_state.pending:
            if st.button("Discard unsent retry"):
                st.session_state.pending = None
                st.rerun()
        return
    st.subheader(selected["title"])
    with st.expander("Conversation settings"):
        with st.form(f"rename_{cid}"):
            title = st.text_input("Title", value=selected["title"])
            if st.form_submit_button("Rename"):
                api.rename_conversation(cid,title)
                st.rerun()
        confirmed = st.checkbox("Confirm conversation deletion", key=f"delete_confirm_{cid}")
        if st.button("Delete conversation", disabled=not confirmed):
            api.delete_conversation(cid)
            if st.session_state.pending and st.session_state.pending["cid"] == cid:
                st.session_state.pending = None
            activate(None)
            st.rerun()
    history = api.history(cid, st.session_state.history_before)
    if history.get("next_before") is not None:
        if st.button("Older turns"):
            st.session_state.history_before = history["next_before"]
            st.rerun()
    if st.session_state.history_before is not None:
        if st.button("Latest turns"):
            st.session_state.history_before = None
            st.rerun()
    for turn in history["items"]:
        show_turn(turn)
    pending = st.session_state.pending
    if pending and pending["cid"] == cid:
        # Commit might have succeeded before disconnect. Always retain the same ID.
        if any(t["client_turn_id"] == pending["turn_id"] for t in history["items"]):
            st.session_state.pending = None
            st.session_state.notice = ""
            st.rerun()
        st.warning("A previous request may have been interrupted. Retry with the same turn ID.")
        if st.session_state.notice:
            st.error(st.session_state.notice)
        retry, discard = st.columns(2)
        if retry.button("Retry turn"):
            send_pending(api,pending,history["revision"])
        if discard.button("Discard retry"):
            st.session_state.pending = None
            st.session_state.notice = ""
            st.rerun()
    elif pending:
        st.info("A retry is pending in another conversation.")
        if st.button("Return to pending conversation"):
            activate(pending["cid"])
            st.rerun()
        if st.button("Discard pending retry"):
            st.session_state.pending = None
            st.session_state.notice = ""
            st.rerun()
    else:
        question = st.chat_input("Ask a question about your documents",
                                 disabled=st.session_state.history_before is not None)
        if question and question.strip():
            pending = {"cid":cid, "question":question.strip(), "turn_id":str(uuid4())}
            st.session_state.pending = pending
            send_pending(api,pending,history["revision"])


if not st.session_state.token:
    login_panel()
else:
    api = APIClient(st.session_state.token)
    try:
        conversations = sidebar(api)
        st.title("Enterprise Knowledge Assistant")
        chat_tab, doc_tab = st.tabs(["Chat","Documents"])
        with chat_tab:
            chat_panel(api, conversations)
        with doc_tab:
            documents_panel(api)
    except APIError as exc:
        show_error(exc)
