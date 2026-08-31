from __future__ import annotations

import json
import logging
import math
import random
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol
from urllib.parse import parse_qs, urlparse

import requests
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import delete, select
from sqlalchemy.orm import Session
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    CouldNotRetrieveTranscript,
    NoTranscriptFound,
    TranscriptsDisabled,
)

from .config import Settings
from .errors import AppError, ProviderError
from .models import (
    ChatMessage,
    ChatSession,
    Summary,
    TranscriptChunk,
    Video,
    VideoProcessingJob,
    JobStatus,
)
from .repositories import (
    JobRepository,
    TokenRepository,
    UserRepository,
    VideoRepository,
)
from .security import (
    create_access_token,
    create_refresh_token,
    hash_password,
    hash_refresh_token,
    verify_password,
)


logger = logging.getLogger(__name__)


YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

SUPADATA_TRANSCRIPT_URL = (
    "https://api.supadata.ai/v1/youtube/transcript"
)

MAX_QUESTION_EVIDENCE_CHUNKS = 4
MAX_EVIDENCE_CHARS_PER_CHUNK = 3500
MAX_KNOWLEDGE_INPUT_CHARS = 12000

GROQ_MAX_ATTEMPTS = 3
GROQ_MAX_BACKOFF_SECONDS = 15


@dataclass(frozen=True)
class TranscriptSegment:
    text: str
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class TranscriptChunkData:
    index: int
    text: str
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    start_seconds: float
    end_seconds: float
    score: float


class KnowledgeOutput(BaseModel):
    executive_summary: str = Field(min_length=1)
    key_takeaways: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    important_concepts: list[str] = Field(default_factory=list)
    actionable_insights: list[str] = Field(default_factory=list)
    prerequisites: list[str] = Field(default_factory=list)
    study_points: list[str] = Field(default_factory=list)


class AIProvider(Protocol):
    model_name: str

    def generate_knowledge(self, text: str) -> KnowledgeOutput:
        ...

    def answer(
        self,
        question: str,
        evidence: list[RetrievedChunk],
    ) -> str:
        ...


class EmbeddingProvider(Protocol):
    def embed_many(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        ...

    def embed_one(
        self,
        text: str,
    ) -> list[float]:
        ...


class YouTubeService:
    def __init__(self, settings: Settings):
        self.settings = settings

    @staticmethod
    def extract_video_id(url: str) -> str:
        parsed = urlparse(url)

        if parsed.scheme not in {"http", "https"}:
            raise AppError(
                "INVALID_YOUTUBE_URL",
                "A valid YouTube HTTP(S) URL is required.",
                422,
            )

        host = parsed.netloc.lower().split(":")[0]

        video_id: str | None = None

        if host == "youtu.be":
            video_id = parsed.path.strip("/").split("/")[0]

        elif host in {
            "youtube.com",
            "www.youtube.com",
            "m.youtube.com",
            "music.youtube.com",
        }:
            if parsed.path == "/watch":
                video_id = parse_qs(
                    parsed.query
                ).get("v", [None])[0]

            elif parsed.path.startswith("/shorts/"):
                parts = parsed.path.strip("/").split("/")

                if len(parts) > 1:
                    video_id = parts[1]

            elif parsed.path.startswith("/embed/"):
                parts = parsed.path.strip("/").split("/")

                if len(parts) > 1:
                    video_id = parts[1]

        if not video_id or not YOUTUBE_ID_RE.fullmatch(video_id):
            raise AppError(
                "INVALID_YOUTUBE_URL",
                "The URL does not contain a supported YouTube video ID.",
                422,
            )

        return video_id

    @staticmethod
    def canonical_url(video_id: str) -> str:
        return f"https://www.youtube.com/watch?v={video_id}"

    def fetch_metadata(
        self,
        video_id: str,
    ) -> dict[str, str | int | None]:

        try:
            response = requests.get(
                "https://www.youtube.com/oembed",
                params={
                    "url": self.canonical_url(video_id),
                    "format": "json",
                },
                timeout=10,
            )

            if response.status_code == 404:
                raise AppError(
                    "VIDEO_NOT_FOUND",
                    "The YouTube video could not be found.",
                    404,
                )

            response.raise_for_status()

            data = response.json()

            return {
                "title": data.get("title"),
                "channel_title": data.get("author_name"),
                "duration_seconds": None,
            }

        except AppError:
            raise

        except requests.RequestException as exc:
            logger.exception(
                "YouTube metadata request failed video_id=%s",
                video_id,
            )

            raise ProviderError(
                "YOUTUBE_METADATA_UNAVAILABLE",
                "YouTube metadata is temporarily unavailable.",
                retryable=True,
            ) from exc

    def _fetch_transcript_from_supadata(
        self,
        video_id: str,
    ) -> list[TranscriptSegment]:

        if not self.settings.supadata_api_key:
            raise ProviderError(
                "SUPADATA_NOT_CONFIGURED",
                "SUPADATA_API_KEY is not configured.",
                retryable=False,
            )

        video_url = self.canonical_url(video_id)

        try:
            response = requests.get(
                SUPADATA_TRANSCRIPT_URL,
                params={
                    "url": video_url,
                    "lang": "en",
                },
                headers={
                    "x-api-key": self.settings.supadata_api_key,
                },
                timeout=30,
            )

            if response.status_code == 401:
                raise ProviderError(
                    "SUPADATA_AUTH_FAILED",
                    "Supadata rejected the configured API key.",
                    retryable=False,
                )

            if response.status_code == 403:
                raise ProviderError(
                    "SUPADATA_FORBIDDEN",
                    "Supadata denied access to the transcript request.",
                    retryable=False,
                )

            if response.status_code == 404:
                raise AppError(
                    "TRANSCRIPT_UNAVAILABLE",
                    "No transcript is available for this YouTube video.",
                    422,
                )

            if response.status_code == 429:
                raise ProviderError(
                    "SUPADATA_RATE_LIMITED",
                    "Supadata rate limit was reached. Please try again later.",
                    retryable=True,
                )

            response.raise_for_status()

            data = response.json()

        except (
            AppError,
            ProviderError,
        ):
            raise

        except requests.RequestException as exc:
            logger.exception(
                "Supadata request failed video_id=%s",
                video_id,
            )

            raise ProviderError(
                "SUPADATA_UNAVAILABLE",
                "The Supadata transcript service is temporarily unavailable.",
                retryable=True,
            ) from exc

        except ValueError as exc:
            raise ProviderError(
                "SUPADATA_INVALID_RESPONSE",
                "Supadata returned an invalid response.",
                retryable=True,
            ) from exc

        content = data.get("content")

        if not isinstance(content, list):
            raise ProviderError(
                "SUPADATA_INVALID_RESPONSE",
                "Supadata returned an unsupported transcript format.",
                retryable=True,
            )

        segments: list[TranscriptSegment] = []

        for item in content:
            if not isinstance(item, dict):
                continue

            text = " ".join(
                str(item.get("text", "")).split()
            )

            offset = item.get("offset")
            duration = item.get("duration")

            if (
                not text
                or not isinstance(offset, (int, float))
                or not isinstance(duration, (int, float))
                or duration < 0
            ):
                continue

            start_seconds = float(offset) / 1000.0

            end_seconds = (
                float(offset + duration)
                / 1000.0
            )

            segments.append(
                TranscriptSegment(
                    text=text,
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                )
            )

        if not segments:
            raise AppError(
                "EMPTY_TRANSCRIPT",
                "The retrieved transcript has no usable content.",
                422,
            )

        logger.info(
            "Supadata transcript retrieved video_id=%s segments=%s",
            video_id,
            len(segments),
        )

        return segments

    def _fetch_transcript_from_youtube_api(
        self,
        video_id: str,
    ) -> list[TranscriptSegment]:

        try:
            raw = (
                YouTubeTranscriptApi()
                .fetch(video_id)
                .to_raw_data()
            )

        except (
            NoTranscriptFound,
            TranscriptsDisabled,
        ) as exc:
            raise AppError(
                "TRANSCRIPT_UNAVAILABLE",
                "No supported transcript is available for this video.",
                422,
            ) from exc

        except CouldNotRetrieveTranscript as exc:
            raise ProviderError(
                "TRANSCRIPT_PROVIDER_ERROR",
                "The transcript provider could not retrieve this video.",
                retryable=True,
            ) from exc

        except Exception as exc:
            logger.exception(
                "YouTube transcript provider failed video_id=%s",
                video_id,
            )

            raise ProviderError(
                "TRANSCRIPT_PROVIDER_ERROR",
                "The transcript provider failed unexpectedly.",
                retryable=True,
            ) from exc

        segments: list[TranscriptSegment] = []

        for item in raw:
            text = " ".join(
                str(item.get("text", "")).split()
            )

            start = item.get("start")
            duration = item.get("duration")

            if (
                not text
                or not isinstance(start, (int, float))
                or not isinstance(duration, (int, float))
                or duration < 0
            ):
                continue

            segments.append(
                TranscriptSegment(
                    text=text,
                    start_seconds=float(start),
                    end_seconds=float(
                        start + duration
                    ),
                )
            )

        if not segments:
            raise AppError(
                "EMPTY_TRANSCRIPT",
                "The retrieved transcript has no usable content.",
                422,
            )

        return segments

    def fetch_transcript(
        self,
        video_id: str,
    ) -> list[TranscriptSegment]:

        return self._fetch_transcript_from_supadata(
            video_id
        )


def chunk_transcript(
    segments: list[TranscriptSegment],
    target_chars: int,
    overlap_segments: int,
) -> list[TranscriptChunkData]:

    chunks: list[TranscriptChunkData] = []

    current: list[TranscriptSegment] = []
    char_count = 0

    for segment in segments:

        if (
            current
            and char_count + len(segment.text) + 1
            > target_chars
        ):
            chunks.append(
                TranscriptChunkData(
                    index=len(chunks),
                    text=" ".join(
                        s.text
                        for s in current
                    ),
                    start_seconds=current[
                        0
                    ].start_seconds,
                    end_seconds=current[
                        -1
                    ].end_seconds,
                )
            )

            current = (
                current[-overlap_segments:]
                if overlap_segments
                else []
            )

            char_count = sum(
                len(s.text) + 1
                for s in current
            )

        current.append(segment)

        char_count += (
            len(segment.text) + 1
        )

    if current:
        chunks.append(
            TranscriptChunkData(
                index=len(chunks),
                text=" ".join(
                    s.text
                    for s in current
                ),
                start_seconds=current[
                    0
                ].start_seconds,
                end_seconds=current[
                    -1
                ].end_seconds,
            )
        )

    return chunks


class HashEmbeddingProvider:
    dimensions = 384

    def embed_one(
        self,
        text: str,
    ) -> list[float]:

        vector = [
            0.0
        ] * self.dimensions

        for token in re.findall(
            r"[a-z0-9]{2,}",
            text.lower(),
        ):
            vector[
                hash(token)
                % self.dimensions
            ] += 1.0

        norm = math.sqrt(
            sum(
                value * value
                for value in vector
            )
        )

        if norm:
            return [
                value / norm
                for value in vector
            ]

        return vector

    def embed_many(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        return [
            self.embed_one(text)
            for text in texts
        ]


class SentenceTransformerEmbeddingProvider:

    def __init__(
        self,
        model_name: str,
    ):

        try:
            from sentence_transformers import (
                SentenceTransformer,
            )

        except ImportError as exc:
            raise ProviderError(
                "EMBEDDING_PROVIDER_UNAVAILABLE",
                "The sentence-transformers package is not installed.",
            ) from exc

        self.model = SentenceTransformer(
            model_name
        )

    def embed_many(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        return self.model.encode(
            texts,
            normalize_embeddings=True,
        ).tolist()

    def embed_one(
        self,
        text: str,
    ) -> list[float]:

        return self.embed_many(
            [text]
        )[0]


class LocalAIProvider:

    model_name = "local-extractive-test-provider"

    def generate_knowledge(
        self,
        text: str,
    ) -> KnowledgeOutput:

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text.strip(),
        )

        useful = [
            sentence
            for sentence in sentences
            if sentence
        ][:5]

        summary = (
            " ".join(useful[:3])
            or (
                "No summary could be generated "
                "from the transcript."
            )
        )

        return KnowledgeOutput(
            executive_summary=summary,
            key_takeaways=useful[:5],
            topics=[],
            important_concepts=[],
            actionable_insights=[],
            prerequisites=[],
            study_points=useful[:5],
        )

    def answer(
        self,
        question: str,
        evidence: list[RetrievedChunk],
    ) -> str:

        if not evidence:
            return (
                "I couldn't find enough information "
                "in this video to answer that confidently."
            )

        return evidence[0].text


class GroqAIProvider:

    def __init__(
        self,
        settings: Settings,
    ):

        if not settings.groq_api_key:
            raise ProviderError(
                "AI_PROVIDER_NOT_CONFIGURED",
                "GROQ_API_KEY is required when AI_PROVIDER=groq.",
                retryable=False,
            )

        try:
            from groq import Groq

        except ImportError as exc:
            raise ProviderError(
                "AI_PROVIDER_UNAVAILABLE",
                "The Groq client package is not installed.",
                retryable=False,
            ) from exc

        self.client = Groq(
            api_key=settings.groq_api_key
        )

        self.model_name = settings.groq_model

    @staticmethod
    def _extract_status_code(
        exc: Exception,
    ) -> int | None:

        status_code = getattr(
            exc,
            "status_code",
            None,
        )

        if isinstance(status_code, int):
            return status_code

        response = getattr(
            exc,
            "response",
            None,
        )

        if response is not None:
            response_status = getattr(
                response,
                "status_code",
                None,
            )

            if isinstance(
                response_status,
                int,
            ):
                return response_status

        return None

    @staticmethod
    def _extract_retry_after(
        exc: Exception,
    ) -> float | None:

        response = getattr(
            exc,
            "response",
            None,
        )

        if response is None:
            return None

        headers = getattr(
            response,
            "headers",
            None,
        )

        if not headers:
            return None

        value = headers.get(
            "retry-after"
        )

        if value is None:
            return None

        try:
            return float(value)

        except (
            TypeError,
            ValueError,
        ):
            return None

    @staticmethod
    def _backoff_seconds(
        attempt: int,
    ) -> float:

        base = 2 ** attempt

        jitter = random.uniform(
            0.0,
            1.0,
        )

        return min(
            base + jitter,
            GROQ_MAX_BACKOFF_SECONDS,
        )

    def _json_completion(
        self,
        system: str,
        user: str,
    ) -> dict:

        for attempt in range(
            GROQ_MAX_ATTEMPTS
        ):

            started_at = time.monotonic()

            try:
                response = (
                    self.client.chat.completions.create(
                        model=self.model_name,
                        temperature=0.1,
                        response_format={
                            "type": "json_object"
                        },
                        messages=[
                            {
                                "role": "system",
                                "content": system,
                            },
                            {
                                "role": "user",
                                "content": user,
                            },
                        ],
                    )
                )

                elapsed = (
                    time.monotonic()
                    - started_at
                )

                logger.info(
                    "Groq request succeeded "
                    "model=%s attempt=%s latency=%.2fs",
                    self.model_name,
                    attempt + 1,
                    elapsed,
                )

                content = (
                    response.choices[0]
                    .message.content
                    or "{}"
                )

                try:
                    return json.loads(
                        content
                    )

                except json.JSONDecodeError as exc:
                    logger.error(
                        "Groq returned invalid JSON "
                        "model=%s content_preview=%s",
                        self.model_name,
                        content[:500],
                    )

                    raise ProviderError(
                        "AI_INVALID_RESPONSE",
                        (
                            "The AI provider returned "
                            "an invalid structured response."
                        ),
                        retryable=False,
                    ) from exc

            except ProviderError:
                raise

            except Exception as exc:

                elapsed = (
                    time.monotonic()
                    - started_at
                )

                status_code = (
                    self._extract_status_code(
                        exc
                    )
                )

                retry_after = (
                    self._extract_retry_after(
                        exc
                    )
                )

                logger.exception(
                    "Groq request failed "
                    "model=%s attempt=%s "
                    "status=%s latency=%.2fs "
                    "error=%s",
                    self.model_name,
                    attempt + 1,
                    status_code,
                    elapsed,
                    str(exc),
                )

                if status_code in {
                    401,
                    403,
                }:
                    raise ProviderError(
                        "AI_PROVIDER_AUTH_ERROR",
                        (
                            "The AI provider rejected "
                            "the application credentials."
                        ),
                        retryable=False,
                    ) from exc

                if status_code == 400:
                    raise ProviderError(
                        "AI_PROVIDER_BAD_REQUEST",
                        (
                            "The AI provider rejected "
                            "the request."
                        ),
                        retryable=False,
                    ) from exc

                if status_code == 413:
                    raise ProviderError(
                        "AI_REQUEST_TOO_LARGE",
                        (
                            "The question context sent "
                            "to the AI provider is too large."
                        ),
                        retryable=False,
                    ) from exc

                if status_code == 429:

                    if (
                        attempt
                        < GROQ_MAX_ATTEMPTS - 1
                    ):

                        wait_seconds = (
                            retry_after
                            if retry_after is not None
                            else self._backoff_seconds(
                                attempt
                            )
                        )

                        wait_seconds = min(
                            wait_seconds,
                            GROQ_MAX_BACKOFF_SECONDS,
                        )

                        logger.warning(
                            "Groq rate limit reached. "
                            "Retrying in %.2fs",
                            wait_seconds,
                        )

                        time.sleep(
                            wait_seconds
                        )

                        continue

                    raise ProviderError(
                        "AI_RATE_LIMITED",
                        (
                            "The AI provider rate limit "
                            "was reached. Please try again "
                            "shortly."
                        ),
                        retryable=True,
                    ) from exc

                if status_code in {
                    500,
                    502,
                    503,
                }:

                    if (
                        attempt
                        < GROQ_MAX_ATTEMPTS - 1
                    ):

                        wait_seconds = (
                            self._backoff_seconds(
                                attempt
                            )
                        )

                        logger.warning(
                            "Temporary Groq failure. "
                            "Retrying in %.2fs",
                            wait_seconds,
                        )

                        time.sleep(
                            wait_seconds
                        )

                        continue

                    raise ProviderError(
                        "AI_PROVIDER_ERROR",
                        (
                            "The AI provider is "
                            "temporarily unavailable."
                        ),
                        retryable=True,
                    ) from exc

                exception_name = (
                    type(exc).__name__
                )

                if exception_name in {
                    "APITimeoutError",
                    "APIConnectionError",
                    "ConnectTimeout",
                    "ReadTimeout",
                    "ConnectionError",
                    "TimeoutError",
                }:

                    if (
                        attempt
                        < GROQ_MAX_ATTEMPTS - 1
                    ):

                        wait_seconds = (
                            self._backoff_seconds(
                                attempt
                            )
                        )

                        logger.warning(
                            "Groq network/timeout "
                            "failure. Retrying in %.2fs",
                            wait_seconds,
                        )

                        time.sleep(
                            wait_seconds
                        )

                        continue

                    raise ProviderError(
                        "AI_PROVIDER_TIMEOUT",
                        (
                            "The AI provider did not "
                            "respond in time."
                        ),
                        retryable=True,
                    ) from exc

                raise ProviderError(
                    "AI_PROVIDER_ERROR",
                    (
                        "The AI provider request "
                        "failed."
                    ),
                    retryable=False,
                ) from exc

        raise ProviderError(
            "AI_PROVIDER_ERROR",
            "The AI provider request failed.",
            retryable=True,
        )

    def generate_knowledge(
        self,
        text: str,
    ) -> KnowledgeOutput:

        material = text[
            :MAX_KNOWLEDGE_INPUT_CHARS
        ]

        result = self._json_completion(
            (
                "Return valid JSON only. Produce grounded "
                "YouTube knowledge using only the supplied "
                "transcript material. "
                "Return exactly these fields: "
                "executive_summary, key_takeaways, topics, "
                "important_concepts, actionable_insights, "
                "prerequisites, study_points. "
                "Lists must contain short strings. "
                "Do not invent facts."
            ),
            (
                "Transcript material:\n"
                f"{material}"
            ),
        )

        try:
            return KnowledgeOutput.model_validate(
                result
            )

        except ValidationError as exc:
            logger.exception(
                "Groq knowledge response failed validation"
            )

            raise ProviderError(
                "AI_INVALID_RESPONSE",
                (
                    "The AI provider returned an "
                    "invalid knowledge object."
                ),
                retryable=False,
            ) from exc

    def answer(
        self,
        question: str,
        evidence: list[RetrievedChunk],
    ) -> str:

        limited_evidence = evidence[
            :MAX_QUESTION_EVIDENCE_CHUNKS
        ]

        packet_parts: list[str] = []

        for item in limited_evidence:

            text = item.text[
                :MAX_EVIDENCE_CHARS_PER_CHUNK
            ]

            packet_parts.append(
                (
                    f"[{item.start_seconds:.1f}s - "
                    f"{item.end_seconds:.1f}s] "
                    f"{text}"
                )
            )

        packet = "\n\n".join(
            packet_parts
        )

        result = self._json_completion(
            (
                "You are a YouTube knowledge assistant. "
                "Answer the user's question using only "
                "the supplied transcript evidence. "
                "You may explain the evidence in simple "
                "language, but do not introduce facts "
                "that are not supported by the evidence. "
                "If the evidence is insufficient, return "
                'exactly {"answer": "INSUFFICIENT_EVIDENCE"}. '
                "Otherwise return JSON containing exactly "
                'one field named "answer".'
            ),
            (
                f"Question:\n{question}\n\n"
                f"Transcript evidence:\n{packet}"
            ),
        )

        answer = result.get(
            "answer"
        )

        if (
            not isinstance(answer, str)
            or not answer.strip()
        ):
            raise ProviderError(
                "AI_INVALID_RESPONSE",
                (
                    "The AI provider returned "
                    "an invalid answer."
                ),
                retryable=False,
            )

        return answer.strip()


def build_ai_provider(
    settings: Settings,
) -> AIProvider:

    if settings.ai_provider == "local":
        return LocalAIProvider()

    if settings.ai_provider == "groq":
        return GroqAIProvider(
            settings
        )

    raise ProviderError(
        "AI_PROVIDER_NOT_CONFIGURED",
        "Unsupported AI_PROVIDER setting.",
        retryable=False,
    )


def build_embedding_provider(
    settings: Settings,
) -> EmbeddingProvider:

    if (
        settings.embedding_provider
        == "hash"
    ):
        return HashEmbeddingProvider()

    if (
        settings.embedding_provider
        == "sentence_transformers"
    ):
        return SentenceTransformerEmbeddingProvider(
            settings.embedding_model
        )

    raise ProviderError(
        "EMBEDDING_PROVIDER_NOT_CONFIGURED",
        "Unsupported EMBEDDING_PROVIDER setting.",
        retryable=False,
    )


def cosine_similarity(
    first: list[float],
    second: list[float],
) -> float:

    if not first or not second:
        return 0.0

    numerator = sum(
        a * b
        for a, b in zip(
            first,
            second,
        )
    )

    denominator = (
        math.sqrt(
            sum(
                a * a
                for a in first
            )
        )
        *
        math.sqrt(
            sum(
                b * b
                for b in second
            )
        )
    ) or 1.0

    return numerator / denominator


class ProcessingService:

    def __init__(
        self,
        db: Session,
        settings: Settings,
        youtube: YouTubeService,
        ai: AIProvider,
        embeddings: EmbeddingProvider,
    ):

        self.db = db
        self.settings = settings
        self.youtube = youtube
        self.ai = ai
        self.embeddings = embeddings

    def _build_knowledge_material(
        self,
        chunks: list[TranscriptChunkData],
    ) -> str:

        if not chunks:
            return ""

        if len(chunks) <= 6:
            selected = chunks
        else:
            indexes = {
                0,
                len(chunks) // 4,
                len(chunks) // 2,
                (len(chunks) * 3) // 4,
                len(chunks) - 1,
            }

            selected = [
                chunks[index]
                for index in sorted(indexes)
            ]

        parts: list[str] = []

        for chunk in selected:

            parts.append(
                (
                    f"[{chunk.start_seconds:.1f}s - "
                    f"{chunk.end_seconds:.1f}s]\n"
                    f"{chunk.text[:2500]}"
                )
            )

        material = "\n\n".join(
            parts
        )

        return material[
            :MAX_KNOWLEDGE_INPUT_CHARS
        ]

    def process(
        self,
        job_id: str,
    ) -> None:

        job = self.db.get(
            VideoProcessingJob,
            job_id,
        )

        if (
            not job
            or job.status
            == JobStatus.CANCELLED
        ):
            return

        job.status = JobStatus.PROCESSING
        job.attempts += 1
        job.started_at = datetime.now(
            UTC
        )
        job.error_code = None
        job.error_message = None

        self.db.commit()

        try:

            video = job.video

            metadata = (
                self.youtube.fetch_metadata(
                    video.youtube_video_id
                )
            )

            video.title = metadata[
                "title"
            ]

            video.channel_title = metadata[
                "channel_title"
            ]

            video.duration_seconds = metadata[
                "duration_seconds"
            ]

            segments = (
                self.youtube.fetch_transcript(
                    video.youtube_video_id
                )
            )

            chunks = chunk_transcript(
                segments,
                self.settings.chunk_target_chars,
                self.settings.chunk_overlap_segments,
            )

            if not chunks:
                raise AppError(
                    "EMPTY_TRANSCRIPT",
                    (
                        "No usable transcript chunks "
                        "were created."
                    ),
                    422,
                )

            logger.info(
                "Video processing video_id=%s "
                "segments=%s chunks=%s",
                video.id,
                len(segments),
                len(chunks),
            )

            self.db.execute(
                delete(
                    TranscriptChunk
                ).where(
                    TranscriptChunk.video_id
                    == video.id
                )
            )

            vectors = (
                self.embeddings.embed_many(
                    [
                        chunk.text
                        for chunk in chunks
                    ]
                )
            )

            self.db.add_all(
                [
                    TranscriptChunk(
                        video_id=video.id,
                        chunk_index=chunk.index,
                        text=chunk.text,
                        start_seconds=chunk.start_seconds,
                        end_seconds=chunk.end_seconds,
                        embedding=vector,
                    )
                    for chunk, vector
                    in zip(
                        chunks,
                        vectors,
                        strict=True,
                    )
                ]
            )

            self.db.flush()

            knowledge_material = (
                self._build_knowledge_material(
                    chunks
                )
            )

            knowledge = (
                self.ai.generate_knowledge(
                    knowledge_material
                )
            )

            existing = self.db.scalar(
                select(Summary).where(
                    Summary.video_id
                    == video.id
                )
            )

            if existing:
                self.db.delete(
                    existing
                )

                self.db.flush()

            self.db.add(
                Summary(
                    video_id=video.id,
                    model_name=self.ai.model_name,
                    **knowledge.model_dump(),
                )
            )

            job.status = (
                JobStatus.COMPLETED
            )

            job.completed_at = (
                datetime.now(UTC)
            )

            self.db.commit()

            logger.info(
                "Video processing completed "
                "video_id=%s job_id=%s",
                video.id,
                job_id,
            )

        except AppError as exc:

            job.status = (
                JobStatus.FAILED
            )

            job.error_code = exc.code
            job.error_message = exc.message

            self.db.commit()

            logger.error(
                "Video processing failed "
                "job_id=%s code=%s message=%s",
                job_id,
                exc.code,
                exc.message,
            )

            if (
                isinstance(
                    exc,
                    ProviderError,
                )
                and exc.retryable
            ):
                raise

        except Exception as exc:

            self.db.rollback()

            job = self.db.get(
                VideoProcessingJob,
                job_id,
            )

            if job:
                job.status = (
                    JobStatus.FAILED
                )

                job.error_code = (
                    "PROCESSING_FAILED"
                )

                job.error_message = (
                    "Video processing failed."
                )

                self.db.commit()

            logger.exception(
                "Unexpected video processing error "
                "job_id=%s",
                job_id,
            )

            raise


class QuestionService:

    def __init__(
        self,
        db: Session,
        settings: Settings,
        ai: AIProvider,
        embeddings: EmbeddingProvider,
    ):

        self.db = db
        self.settings = settings
        self.ai = ai
        self.embeddings = embeddings

    def _retrieve(
        self,
        video_id: str,
        question: str,
    ) -> list[RetrievedChunk]:

        query = (
            self.embeddings.embed_one(
                question
            )
        )

        if (
            self.db.bind
            and self.db.bind.dialect.name
            == "postgresql"
        ):

            distance = (
                TranscriptChunk.embedding
                .cosine_distance(query)
                .label("distance")
            )

            rows = self.db.execute(
                select(
                    TranscriptChunk,
                    distance,
                )
                .where(
                    TranscriptChunk.video_id
                    == video_id,
                    TranscriptChunk.embedding.is_not(
                        None
                    ),
                )
                .order_by(
                    distance
                )
                .limit(
                    MAX_QUESTION_EVIDENCE_CHUNKS
                )
            ).all()

            results: list[
                RetrievedChunk
            ] = []

            for row, value in rows:

                score = (
                    1 - float(value)
                )

                if (
                    score
                    >= self.settings.retrieval_min_score
                ):

                    results.append(
                        RetrievedChunk(
                            text=row.text,
                            start_seconds=row.start_seconds,
                            end_seconds=row.end_seconds,
                            score=score,
                        )
                    )

            logger.info(
                "RAG retrieval video_id=%s "
                "results=%s scores=%s",
                video_id,
                len(results),
                [
                    round(
                        item.score,
                        4,
                    )
                    for item in results
                ],
            )

            return results

        rows = self.db.scalars(
            select(
                TranscriptChunk
            ).where(
                TranscriptChunk.video_id
                == video_id,
                TranscriptChunk.embedding.is_not(
                    None
                ),
            )
        ).all()

        scored = sorted(
            (
                RetrievedChunk(
                    text=row.text,
                    start_seconds=row.start_seconds,
                    end_seconds=row.end_seconds,
                    score=cosine_similarity(
                        query,
                        row.embedding,
                    ),
                )
                for row in rows
            ),
            key=lambda item: item.score,
            reverse=True,
        )

        results = [
            item
            for item in scored[
                :MAX_QUESTION_EVIDENCE_CHUNKS
            ]
            if (
                item.score
                >= self.settings.retrieval_min_score
            )
        ]

        logger.info(
            "Local RAG retrieval video_id=%s "
            "results=%s scores=%s",
            video_id,
            len(results),
            [
                round(
                    item.score,
                    4,
                )
                for item in results
            ],
        )

        return results

    def _get_or_create_session(
        self,
        user_id: str,
        video_id: str,
        session_id: str | None = None,
    ) -> ChatSession:

        if session_id:

            session = self.db.scalar(
                select(ChatSession).where(
                    ChatSession.id
                    == session_id,
                    ChatSession.user_id
                    == user_id,
                    ChatSession.video_id
                    == video_id,
                )
            )

            if not session:
                raise AppError(
                    "CHAT_SESSION_NOT_FOUND",
                    (
                        "The requested chat session "
                        "does not exist."
                    ),
                    404,
                )

            return session

        session = self.db.scalar(
            select(ChatSession)
            .where(
                ChatSession.user_id
                == user_id,
                ChatSession.video_id
                == video_id,
            )
            .order_by(
                ChatSession.created_at.desc()
            )
        )

        if session:
            return session

        session = ChatSession(
            user_id=user_id,
            video_id=video_id,
        )

        self.db.add(
            session
        )

        self.db.flush()

        return session

    def answer(
        self,
        user_id: str,
        video_id: str,
        question: str,
        session_id: str | None = None,
    ) -> tuple[
        str,
        list[RetrievedChunk],
        bool,
    ]:

        question = question.strip()

        if not question:
            raise AppError(
                "EMPTY_QUESTION",
                "Please enter a question.",
                422,
            )

        evidence = self._retrieve(
            video_id,
            question,
        )

        insufficient = not evidence

        if insufficient:

            answer = (
                "I couldn't find enough information "
                "in this video to answer that confidently."
            )

        else:

            logger.info(
                "Sending question to AI "
                "video_id=%s evidence_chunks=%s "
                "context_chars=%s",
                video_id,
                len(evidence),
                sum(
                    len(item.text)
                    for item in evidence
                ),
            )

            answer = self.ai.answer(
                question,
                evidence,
            )

        if (
            answer.strip()
            == "INSUFFICIENT_EVIDENCE"
        ):

            insufficient = True

            answer = (
                "I couldn't find enough information "
                "in this video to answer that confidently."
            )

        session = (
            self._get_or_create_session(
                user_id=user_id,
                video_id=video_id,
                session_id=session_id,
            )
        )

        self.db.add_all(
            [
                ChatMessage(
                    session_id=session.id,
                    role="user",
                    content=question,
                ),
                ChatMessage(
                    session_id=session.id,
                    role="assistant",
                    content=answer,
                    evidence=[
                        {
                            "timestamp_seconds": (
                                item.start_seconds
                            ),
                            "text": item.text,
                            "score": item.score,
                        }
                        for item in evidence
                    ],
                ),
            ]
        )

        self.db.commit()

        logger.info(
            "Question answered "
            "user_id=%s video_id=%s session_id=%s",
            user_id,
            video_id,
            session.id,
        )

        return (
            answer,
            evidence,
            insufficient,
        )


class AuthService:

    def __init__(
        self,
        db: Session,
        settings: Settings,
    ):

        self.db = db
        self.settings = settings

        self.users = UserRepository(
            db
        )

        self.tokens = TokenRepository(
            db
        )

    def register(
        self,
        email: str,
        password: str,
    ):

        if self.users.by_email(
            email
        ):
            raise AppError(
                "EMAIL_ALREADY_REGISTERED",
                (
                    "An account with that "
                    "email already exists."
                ),
                409,
            )

        user = self.users.create(
            email,
            hash_password(password),
        )

        self.db.commit()

        return user

    def login(
        self,
        email: str,
        password: str,
    ):

        user = self.users.by_email(
            email
        )

        if (
            not user
            or not verify_password(
                password,
                user.password_hash,
            )
        ):
            raise AppError(
                "INVALID_CREDENTIALS",
                "Invalid email or password.",
                401,
            )

        if not user.is_active:
            raise AppError(
                "ACCOUNT_INACTIVE",
                "This account is inactive.",
                401,
            )

        return self._issue_tokens(
            user
        )

    def _issue_tokens(
        self,
        user,
        prior=None,
    ):

        raw_refresh, token_hash = (
            create_refresh_token()
        )

        from .models import RefreshToken

        token = RefreshToken(
            user_id=user.id,
            token_hash=token_hash,
            expires_at=(
                datetime.now(UTC)
                + timedelta(
                    days=self.settings.refresh_token_days
                )
            ),
        )

        self.db.add(
            token
        )

        self.db.flush()

        if prior:
            self.tokens.revoke(
                prior
            )

            prior.replaced_by_id = (
                token.id
            )

        self.db.commit()

        return (
            create_access_token(
                str(user.id),
                user.role.value,
                self.settings,
            ),
            raw_refresh,
            user,
        )

    def refresh(
        self,
        raw_token: str,
    ):

        token = (
            self.tokens.active_by_hash(
                hash_refresh_token(
                    raw_token
                )
            )
        )

        if (
            not token
            or token.expires_at
            <= datetime.now(UTC)
        ):
            raise AppError(
                "INVALID_REFRESH_TOKEN",
                (
                    "Invalid or expired "
                    "refresh token."
                ),
                401,
            )

        return self._issue_tokens(
            token.user,
            prior=token,
        )

    def logout(
        self,
        raw_token: str,
    ) -> None:

        token = (
            self.tokens.active_by_hash(
                hash_refresh_token(
                    raw_token
                )
            )
        )

        if token:
            self.tokens.revoke(
                token
            )

            self.db.commit()


class VideoSubmissionService:

    def __init__(
        self,
        db: Session,
        settings: Settings,
    ):

        self.db = db
        self.settings = settings

        self.videos = VideoRepository(
            db
        )

        self.jobs = JobRepository(
            db
        )

    def submit(
        self,
        user_id: str,
        url: str,
    ):

        youtube = YouTubeService(
            self.settings
        )

        youtube_id = (
            youtube.extract_video_id(
                url
            )
        )

        video = (
            self.videos.by_youtube_id(
                youtube_id
            )
        )

        created = False

        if not video:

            video = self.videos.create(
                youtube_id,
                youtube.canonical_url(
                    youtube_id
                ),
            )

            created = True

        self.videos.grant_history(
            user_id,
            video.id,
        )

        job = (
            self.jobs.active_for_video(
                video.id
            )
        )

        if (
            not job
            and not video.summary
        ):

            job = self.jobs.create(
                video.id,
                user_id,
            )

            created = True

        self.db.commit()

        return (
            video,
            job,
            created,
        )