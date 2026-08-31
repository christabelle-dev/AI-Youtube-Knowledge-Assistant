# AI YouTube Knowledge Assistant

This project migrates the supplied standalone Streamlit YouTube summarizer into a service-oriented application. The original files are deliberately not modified; their useful transcript and Groq concepts were moved behind backend integrations.

## Architecture

```text
Streamlit (frontend) -> FastAPI (/api/v1) -> PostgreSQL + pgvector
                                      |-> Redis rate limits + RQ queue -> worker
                                                                     |-> YouTube + AI/embedding providers
```

The frontend only holds an access token in its Streamlit session and calls FastAPI. It does not import YouTube, AI, database, or worker code, and it has no database/JWT/LLM secrets.

## Run locally

1. Copy `.env.example` to `.env` and replace `JWT_SECRET` with a secure, random value of at least 32 characters.
2. From this directory, start the stack:

   ```bash
   docker compose up --build
   ```

3. Open the frontend at `http://localhost:8501`, API docs at `http://localhost:8000/docs`, and health at `http://localhost:8000/health`.

For a free local-development path, retain `AI_PROVIDER=local`. Set `AI_PROVIDER=groq` and `GROQ_API_KEY` to use Groq synthesis. `sentence-transformers` downloads its model the first time embeddings are generated; this needs network access or a pre-populated model cache.

## Environment variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `JWT_SECRET` | Yes | Access-token signing key; 32+ characters. |
| `AI_PROVIDER` | Yes | `local` for deterministic development or `groq`. |
| `EMBEDDING_PROVIDER` | Yes | `sentence_transformers` in normal local development; `hash` only for tests/offline diagnostics. |
| `GROQ_API_KEY` | Only for Groq | Server-only provider credential. |
| `DATABASE_URL` / `REDIS_URL` | Docker supplies defaults | Backend infrastructure endpoints. |
| `CORS_ORIGINS` | Recommended | Allowed browser origins. |

Do not put `JWT_SECRET`, `GROQ_API_KEY`, database credentials, or `YOUTUBE_API_KEY` in Streamlit code or Streamlit secrets.

## Worker pipeline

`POST /api/v1/videos` validates a YouTube URL, canonicalizes its ID, grants the submitting user a private history link, reuses an active/shared video job when possible, and returns immediately. An RQ worker then fetches public metadata, retrieves timestamped transcript segments, chunks them, embeds and persists chunks, performs hierarchical structured synthesis, and marks the durable PostgreSQL job completed or failed. Transient provider failures are retried by RQ; permanent transcript failures are persisted without infinite retries.

Videos are deduplicated by canonical YouTube video ID. Shared processing is safe because history/authorization links are per user; a user who has not submitted a video cannot read another user’s history, job, summary, or transcript-derived answers.

## Grounded Q&A

Question answering embeds only the user question, retrieves up to five vector-nearest chunks from pgvector (with a SQLite fallback only for tests), filters by a minimum relevance score, and sends only those chunks to the configured AI provider. Answers include transcript evidence and timestamps. When no chunk passes the threshold, the service returns the explicit insufficient-evidence response rather than calling the model to invent an answer.

## Security

- Argon2id password hashing via `argon2-cffi`
- Short-lived JWT access tokens and opaque, hashed, rotated refresh tokens
- Ownership checks on every video/job/summary/history/question path (404 policy for unowned resources)
- Redis-backed, configurable rate limits for authentication, ingestion, and questions
- Pydantic request validation, request-size limiting, restricted CORS, request IDs, safe error envelopes, and non-secret logging

## Tests

Install backend dependencies, then run:

```bash
cd backend
pytest -q
```

The suite covers URL parsing, timestamp-preserving chunking, register/login/refresh/logout, mandatory User A/User B isolation, duplicate-submission reuse, and the unrelated-question insufficient-evidence case. The tests use SQLite plus the explicitly named `hash` embedding/test provider; production uses PostgreSQL/pgvector and a real embedding model.

## Known limitations

- YouTube can deny, disable, omit, or rate-limit transcripts. Those failures surface as persisted job failures; there is no unsupported silent success.
- The local AI provider is deliberately deterministic for free development/tests, not a replacement for a production LLM. Groq usage requires a valid account/key and remains subject to provider availability and limits.
- The supplied source files had no database or deployment history. Docker infrastructure and migrations are included, but production deployment still needs managed secrets, TLS termination, backups, monitoring/alerting, a suitable Redis/PostgreSQL service, and load testing.
- Title search was intentionally not retained as the primary ingestion path. URL ingestion avoids ambiguous search selection.
