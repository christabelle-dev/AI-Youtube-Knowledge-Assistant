# AI YouTube Knowledge Assistant

An AI-powered application that turns YouTube videos into searchable knowledge.

Users can submit a YouTube video, generate a structured summary, and ask questions about the video's content using Retrieval-Augmented Generation (RAG). Answers are grounded in transcript evidence and include timestamps so users can verify where the information came from.

The application is built as a service-oriented system with a FastAPI backend, PostgreSQL/pgvector, Redis, an asynchronous RQ worker, and a Streamlit frontend.

## Features

- YouTube video ingestion and canonical URL handling
- Asynchronous video processing with Redis + RQ
- Timestamp-preserving transcript extraction and chunking
- Sentence Transformer embeddings
- PostgreSQL + pgvector semantic search
- Retrieval-Augmented Generation (RAG)
- Transcript-grounded question answering
- Timestamped transcript evidence for answers
- Structured video summaries
- Persistent chat sessions
- JWT-based authentication
- Argon2id password hashing
- Refresh-token rotation and revocation
- Per-user video ownership and authorization
- Redis-backed rate limiting
- Duplicate video processing reuse
- Request validation and safe error responses
- Dockerized development environment
- Automated backend tests

## Architecture

```text
                         ┌──────────────────────┐
                         │      Streamlit       │
                         │       Frontend       │
                         └──────────┬───────────┘
                                    │ HTTP
                                    ▼
                         ┌──────────────────────┐
                         │       FastAPI        │
                         │       REST API       │
                         └───────┬───────┬──────┘
                                 │       │
                    ┌────────────┘       └──────────────┐
                    ▼                                   ▼
          ┌──────────────────┐                 ┌─────────────────┐
          │ PostgreSQL +     │                 │     Redis       │
          │    pgvector      │                 │ Rate Limits +   │
          │                  │                 │    RQ Queue     │
          └──────────────────┘                 └────────┬────────┘
                                                        │
                                                        ▼
                                               ┌─────────────────┐
                                               │    RQ Worker    │
                                               │ Video Processing │
                                               └────────┬────────┘
                                                        │
                                      ┌─────────────────┼─────────────────┐
                                      ▼                 ▼                 ▼
                                   YouTube              AI           Embeddings