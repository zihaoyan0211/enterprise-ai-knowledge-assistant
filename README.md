# Enterprise AI Knowledge Assistant

A retrieval-augmented workspace for answering questions about internal policies, handbooks, and procedures. Upload PDF or DOCX files, ask natural-language questions, and inspect the quoted passages behind each answer. The assistant searches documents owned by the signed-in user and abstains when it cannot establish sufficient evidence.

## Engineering highlights

- **Recoverable document indexing.** If a worker stops during parsing or embedding, another worker can reclaim the job after its lease expires. Chunks become searchable together when the document reaches `ready`. [Ingestion and indexing](#ingestion-and-indexing)
- **Evidence and access checks.** A search cache hit still goes through PostgreSQL authorization. If a cited source is deleted after a conversation turn, the history and retry APIs redact the affected answer. [Hybrid retrieval](#hybrid-retrieval), [grounded answers](#grounded-answers-and-multi-turn-conversations)
- **Safe retries for chat.** A client can retry an interrupted request with the same turn ID and payload to retrieve the committed result. Progress arrives during processing, and answer fragments are released after commit. [Conversation API](#api)
- **Measured retrieval trade-offs.** The benchmark runs semantic, keyword, hybrid, and reranked search on the same labeled queries. On the small demo corpus, reranking added latency and slightly reduced NDCG@5. [Sample results](#recorded-sample-results)

## Quick start

Use Python 3.11 or newer, Docker with Compose, and a Gemini Developer API key for chat and agent requests. The first indexing and search runs may download tokenizers and models from Hugging Face. PostgreSQL and Redis run in Compose. The API, workers, and Streamlit run on the host.

### 1. Install dependencies and configure the app

Run from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
python -c 'import secrets; print(secrets.token_hex(32))'
```

Add the generated value as `JWT_SECRET` in `.env`, and set `GOOGLE_API_KEY` to your Gemini Developer API key. Use `LLM_MODEL` to select a model available to that key. The example defaults to `gemini-3.5-flash-lite`. You can use document ingestion and search without configuring Gemini.

### 2. Start PostgreSQL and Redis

```bash
docker compose up -d postgres redis
docker compose exec -T postgres sh -c 'pg_isready -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
docker compose exec -T redis redis-cli ping
python -m alembic upgrade head
```

Wait for `pg_isready` to report `accepting connections` and Redis to return `PONG` before migrating. The Redis health check in the current Compose file uses `redis_cli`. Use the direct `redis-cli ping` check above, or correct the spelling before using `docker compose up --wait`.

### 3. Start the application processes

Run each command in its own terminal, from the repository root with the virtual environment active.

| Process | Command |
| --- | --- |
| FastAPI | `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000` |
| Ingestion worker | `python -m app.workers.ingestion` |
| Embedding worker | `python -m app.workers.embedding` |
| Streamlit | `python -m streamlit run frontend/streamlit_app.py --server.address 127.0.0.1` |

Open [Streamlit](http://127.0.0.1:8501) to use the app, [Swagger UI](http://127.0.0.1:8000/docs) to explore the API, and [readiness](http://127.0.0.1:8000/readyz) to check PostgreSQL and Redis connectivity.

### 4. Try the sample workspace

1. Create an account, sign in, and upload the two synthetic documents. [Employee handbook](data/demo/employee_handbook.pdf), [remote work policy](data/demo/remote_work_policy.docx)
2. Refresh the document list until both entries show `ready`, then create a conversation.
3. Ask “What is the paid sick leave policy for employees?” and follow up in the same conversation with “How many days is that each year?” The handbook states 10 days of paid sick leave annually on page 2. Expand **Sources** to inspect the citation.
4. Ask “What is the reimbursement limit for business-class international airfare?” to try a question outside the sample corpus.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit or API client] --> API[FastAPI]
    API -->|PDF or DOCX upload| Files[Local upload directory]
    API -->|Owner-scoped metadata and job state| DB[(PostgreSQL and pgvector)]
    DB -->|Pending documents| Ingest[Ingestion worker]
    Files --> Ingest
    Ingest -->|Prepared chunks| DB
    DB -->|Processed documents| Embed[Embedding worker]
    Embed -->|Atomic index publication| DB
    Embed <--> Cache[(Redis)]
    API -->|Search| Search[Hybrid retrieval]
    API -->|Single-turn chat| Generate[Citation-validated RAG]
    API -->|Agent and conversation turns| Agent[LangGraph]
    Agent --> Search
    Agent --> Generate
    Generate -->|Single-turn retrieval| Search
    Search <--> DB
    Search <--> Cache
    Agent --> Gemini[Gemini Developer API]
    Generate --> Gemini
```

### Ingestion and indexing

Uploads return `202 Accepted`. The document record advances through `pending → processing → processed → indexing → ready`. The first worker extracts text with PyMuPDF or python-docx, cleans it, and chunks it on tokenizer boundaries. The defaults are 350 tokens per chunk with 50 tokens of overlap. PDF chunks retain page metadata, and DOCX chunks can retain section headings.

The embedding worker batches passages through `BAAI/bge-small-en-v1.5` and publishes 384-dimensional, L2-normalized vectors. PostgreSQL doubles as the work queue. Workers claim jobs with `FOR UPDATE SKIP LOCKED`, release the row lock while processing, and check a claim token when saving results. This lets another worker recover an expired claim and prevents the previous worker from publishing after the job has been reclaimed or invalidated by deletion. The embedding worker writes the final chunks and sets `ready` in one transaction. Exhausted attempts leave the document in `failed`, and the ingestion worker handles asynchronous deletion. [Worker implementations](app/workers), [indexing recovery tests](tests/api/test_embedding_indexing.py)

### Hybrid retrieval

Semantic search uses pgvector cosine distance to match paraphrases. Keyword search uses PostgreSQL full-text search with an English `tsvector`, a GIN index, and cover-density ranking to match policy terms. Reciprocal rank fusion combines the two result lists by position, so the two scoring systems need no shared scale. The `hybrid_rerank` mode then scores the shortlist with `cross-encoder/ms-marco-MiniLM-L6-v2`.

Exact vector search ranks the full authorized candidate set and gives the benchmark a baseline. The search API also exposes approximate HNSW search. It falls back to exact search when filters leave the HNSW query with fewer candidates than requested. [Retrieval queries](app/repositories/retrieval.py)

Queries can filter by document IDs, file type, PDF page, or section. Retrieval requires ready documents owned by the caller and a matching embedding profile. The Redis retrieval key includes the owner, the indexed corpus signature, the model profiles, and the search parameters. Redis stores chunk references and scores. On a hit, PostgreSQL supplies the current text and applies the ownership and readiness filters again. [Retrieval service](app/services/retrieval_service.py), [cache authorization tests](tests/api/test_search.py)

### Grounded answers and multi-turn conversations

- **Single-turn RAG** packs retrieved chunks into a token budget and calls Gemini through `google-genai` with a JSON schema. Each proposed claim must cite an exact quote from the supplied chunks. The service validates source IDs and quotes, records quote offsets, and rechecks access before returning the answer. A second model call verifies claim support by default. [Generation service](app/services/generation_service.py)
- **LangGraph agent** classifies intent, rewrites follow-ups, runs several read-only searches, fuses results across queries, and grades evidence. The server binds the authenticated user and selected document filters to the search tool. The model supplies the query text. The defaults allow two rounds and three queries per round, with retries driven by missing evidence. Standalone agent threads use owner-scoped checkpoints stored in memory or PostgreSQL. [Agent graph](app/rag/agent/graph.py), [search tool](app/rag/agent/tools.py), [checkpoint runtime](app/services/agent_service.py)
- **Conversations** read a snapshot of prior questions and optional summaries from PostgreSQL, then run inference outside the database transaction. A short write transaction checks the conversation revision and commits the messages, citations, and turn ID together. A repeated request with the same turn ID can replay that commit. On history reads and replays, the service checks whether citations still refer to authorized, unchanged chunks and redacts answers whose evidence is unavailable. [Conversation service](app/services/conversation_service.py), [conversation tests](tests/api/test_conversations_api.py)
- **SSE delivery** sends live progress during a conversation turn, then releases validated answer fragments and a terminal `final` event after the transaction commits. Standalone chat assembles and validates the answer before opening its SSE response. A conversation stream can end with an `error` event even when the HTTP status is `200`. [Conversation stream](app/api/routes/conversations.py), [chat stream](app/api/routes/chat.py)

### Data model

| Tables | Purpose |
| --- | --- |
| `users`, `documents` | Accounts, file metadata, worker state, and document ownership |
| `prepared_chunks`, `chunks` | Staged text and published chunks with vectors and searchable text |
| `conversations`, `messages`, `citations` | Owner-scoped chats, user and assistant messages, and evidence references |
| `conversation_states`, `conversation_turns` | Revisions, topic summaries, committed turn ordinals, and client turn IDs |

Alembic manages the application schema and the `vector` extension. If you enable the PostgreSQL agent checkpointer, LangGraph manages its checkpoint tables at API startup. [Database migrations](migrations/versions)

## API

All application routes below use `/api/v1` as a prefix. Register with JSON, then log in with form fields `username` (your email) and `password`. Pass the returned access token as `Authorization: Bearer <token>` for protected routes. [OpenAPI schema](http://127.0.0.1:8000/openapi.json)

| Method and path | Purpose |
| --- | --- |
| `POST /auth/register`, `POST /auth/login`, `GET /auth/me` | Create an account, obtain a JWT, and inspect the current account |
| `POST /documents`, `GET /documents` | Upload a multipart `file` or list owned documents |
| `GET /documents/{document_id}`, `DELETE /documents/{document_id}` | Track ingestion or request deletion |
| `POST /search` | Return ranked chunks with source metadata |
| `POST /chat`, `POST /chat/stream` | Return a single-turn answer as JSON or validated SSE |
| `POST /agent/chat`, `DELETE /agent/threads/{thread_id}` | Run the standalone agent or clear its checkpoint |
| `POST /conversations`, `GET /conversations` | Create or list persisted conversations |
| `GET /conversations/{cid}`, `PATCH /conversations/{cid}`, `DELETE /conversations/{cid}` | Read, rename, or delete a conversation |
| `GET /conversations/{cid}/messages` | Read paginated conversation history |
| `POST /conversations/{cid}/turns`, `POST /conversations/{cid}/turns/stream` | Commit a turn and return JSON or SSE |

For example, after uploading and indexing the handbook, send a search with the JWT from login.

```bash
curl --fail-with-body http://127.0.0.1:8000/api/v1/search \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"query":"annual paid sick leave","mode":"hybrid_rerank","top_k":3}'
```

For conversation turns, generate a UUID in `client_turn_id` for each new user action and reuse it with the same payload to retry an interrupted request. If you send `expected_revision`, use the latest revision returned by the conversation API. A stale revision or a reused turn ID with a different payload can produce a `409` conflict.

## Configuration and monitoring

| Setting | What it controls |
| --- | --- |
| `DATABASE_URL`, `REDIS_URL` | PostgreSQL and Redis connections |
| `JWT_SECRET` | Required HS256 signing secret of at least 32 bytes. Access tokens expire after 30 minutes by default. |
| `GOOGLE_API_KEY`, `LLM_MODEL` | Gemini key and model for chat, agent turns, and optional summaries |
| `EMBEDDING_DEVICE`, `RERANKER_DEVICE` | `auto`, `cpu`, or `mps`. The example pins both model revisions. |
| `UPLOAD_DIR`, `MAX_UPLOAD_MB` | Local file path shared by the API and ingestion worker, and size limit of 25 MB by default |
| `AGENT_CHECKPOINT_BACKEND` | `memory` by default or `postgres` for standalone agent threads |
| `BACKEND_URL` | Streamlit's API URL, defaulting to `http://127.0.0.1:8000` |
| `METRICS_TOKEN` | Separate bearer token for `/metrics`. An empty value disables the endpoint. |

See [.env.example](.env.example) and the [settings class](app/core/config.py) for worker polling, cache TTLs, token budgets, and conversation limits.

`/livez` checks process liveness. `/readyz` checks PostgreSQL and Redis with a three-second timeout. `/health/live` and `/health/ready` are also available, with `/health/ready` returning per-dependency status. `/metrics` exports process-local Prometheus metrics for HTTP outcomes, conversation SSE milestones, stage latency, retrieval cache hits, reported model usage, and process resources. [Prometheus scrape example](monitoring/prometheus.yml.example), [PromQL examples](monitoring/promql.md)

## Evaluation

Use a dedicated account with only the two demo documents indexed. Set `BENCHMARK_TOKEN` to that account's access token in the shell running the benchmarks. Generation, agent, and conversation runs call Gemini.

```bash
python -m scripts.benchmark_embeddings --count 256 --repeats 5 --batch-sizes 8 16 32
python -m evaluation.benchmark_retrieval --k 5 --repeats 3 --vector-mode exact
python -m evaluation.benchmark_retrieval --k 5 --repeats 3 --vector-mode hnsw
python -m evaluation.benchmark_generation --review-output reports/generation-review-run.jsonl
python -m evaluation.benchmark_agent --mode baseline
python -m evaluation.benchmark_agent --mode agent
python -m evaluation.benchmark_conversation --cache off --variant reference \
  --output reports/conversation-reference.json
```

The retrieval harness scores Recall@K, MRR@K, and NDCG@K, with server and client latency. Generation and agent runs check answer-versus-abstain decisions, citation contracts, labeled sources, and expected phrases. The conversation harness measures client-side time to first progress, first validated answer fragment, and final response. It also reports logical failures and model-reported token usage, and supports optional latency, quality, and error-rate gates.

After annotating an exported review file, use `python -m evaluation.score_human_review reports/generation-review-run.jsonl` to report human scores and review coverage. Use `python -m evaluation.compare_production BASELINE.json CANDIDATE.json` to compare conversation reports built from the same dataset.

### Recorded sample results

| Run | Corpus and settings | Recorded outcome |
| --- | --- | --- |
| Embedding | 256 passages, batch size 32, five repeats | CPU 141.47 passages/s, Apple MPS 571.20 passages/s |
| Exact retrieval | Five queries, three repeats per mode, K=5 | Hybrid Recall@5 1.0000, NDCG@5 1.0000, median server latency 18.44 ms |
| HNSW retrieval | Same corpus, repeats, and K | Hybrid Recall@5 1.0000, NDCG@5 1.0000, median server latency 15.68 ms |
| Conversation smoke | Nine turns, concurrency 1, cache off, zero warmup | Four completed, five stream errors, 55.6% noncompletion |

The retrieval sample covers two documents and five unique questions. In exact mode, reranking moved median server latency from 18.44 ms to 26.04 ms and NDCG@5 from 1.0000 to 0.9839. The sample supports checking how each retrieval stage behaves. Performance and relevance conclusions for a larger corpus need a larger labeled set. [Embeddings](evaluation/embedding_benchmark.json), [exact retrieval](evaluation/retrieval_exact_results.json), [HNSW retrieval](evaluation/retrieval_hnsw_results.json)

For the four completed smoke turns, median time to first progress was 33 ms and median time to first validated answer text was 10.93 s. These measurements capture how soon the UI can show work in progress and how long users wait for an answer. The harness uses the terminal SSE event to distinguish completed turns from stream errors. [Conversation smoke report](reports/module10_smoke.json)

## Tests

Start PostgreSQL and Redis as described above and complete the local `.env` setup, including `JWT_SECRET`. Create a separate database named `knowledge_test_db` once. The fixtures require `TEST_DATABASE_URL` to point to that exact database name.

```bash
docker compose exec -T postgres sh -c 'createdb -U "$POSTGRES_USER" knowledge_test_db'
export TEST_DATABASE_URL='postgresql+psycopg://knowledge_user:local_dev_password@127.0.0.1:5432/knowledge_test_db'
DATABASE_URL="$TEST_DATABASE_URL" python -m alembic upgrade head
python -m pytest -q
```

Adjust the test URL credentials if you changed the example PostgreSQL account. The suite covers authentication and owner isolation, worker retries and index publication, retrieval and generation, conversation replay and citation redaction, Streamlit interactions, and SSE timing. Tests for model behavior substitute deterministic implementations for the provider and local models where appropriate. [Tests](tests)

## Scope and deployment

- The active retrieval profile uses one English embedding model and English full-text configuration. PDF ingestion requires extractable text. Scanned PDFs typically need OCR before upload.
- Access control is based on signed bearer tokens, Argon2id password hashes, and owner filters in application queries. Enterprise SSO, organization-level RBAC, PostgreSQL row-level security, and token revocation are outside the current implementation.
- Embedding and reranking run locally. The generation and agent paths can send authorized passages and conversation context to the Gemini Developer API. Use documents approved for that processing and keep `.env` and local uploads out of version control.
- The checked-in Compose file provides PostgreSQL and Redis. The Dockerfile is empty, and the documented setup runs application processes on the host. The monitoring YAML is a scrape configuration example for a reachable API target.

## Repository layout

| Path | Contents |
| --- | --- |
| [`app/api/`](app/api) | HTTP routes and authentication dependencies |
| [`app/services/`](app/services) and [`app/repositories/`](app/repositories) | Workflows, authorization checks, caches, and database queries |
| [`app/rag/`](app/rag) | Parsing, chunking, retrieval models, generation contracts, and the LangGraph workflow |
| [`app/workers/`](app/workers) | Ingestion, embedding, and deletion processing |
| [`app/models/`](app/models) and [`migrations/`](migrations) | Database entities and schema changes |
| [`frontend/`](frontend) | Streamlit interface and HTTP/SSE client |
| [`evaluation/`](evaluation), [`scripts/`](scripts), and [`reports/`](reports) | Labeled datasets, benchmark runners, sample generation, and recorded results |
| [`app/observability/`](app/observability) and [`monitoring/`](monitoring) | Metrics middleware, operational probes, and Prometheus examples |
