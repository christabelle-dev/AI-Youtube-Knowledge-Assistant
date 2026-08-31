from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field, HttpUrl

from .models import JobStatus, Role


class APIModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterRequest(APIModel):
    email: EmailStr
    password: str = Field(min_length=12, max_length=128)


class LoginRequest(RegisterRequest):
    pass


class RefreshRequest(APIModel):
    refresh_token: str = Field(min_length=20, max_length=512)


class UserResponse(APIModel):
    id: uuid.UUID
    email: EmailStr
    role: Role


class TokenResponse(APIModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    user: UserResponse


class VideoSubmission(APIModel):
    url: HttpUrl


class JobResponse(APIModel):
    id: uuid.UUID
    video_id: uuid.UUID
    status: JobStatus
    attempts: int
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class VideoResponse(APIModel):
    id: uuid.UUID
    youtube_video_id: str
    canonical_url: str
    title: str | None = None
    channel_title: str | None = None
    duration_seconds: int | None = None
    created_at: datetime


class VideoSubmissionResponse(APIModel):
    video: VideoResponse
    job: JobResponse | None = None
    reused: bool


class SummaryResponse(APIModel):
    executive_summary: str
    key_takeaways: list[str]
    topics: list[str]
    important_concepts: list[str]
    actionable_insights: list[str]
    prerequisites: list[str]
    study_points: list[str]


class QuestionRequest(APIModel):
    question: str = Field(min_length=3, max_length=2_000)
    session_id: uuid.UUID | None = None


class EvidenceResponse(APIModel):
    timestamp_seconds: float
    text: str
    score: float


class AnswerResponse(APIModel):
    answer: str
    sources: list[EvidenceResponse]
    insufficient_evidence: bool
    session_id: uuid.UUID | None = None


class ChatMessageResponse(APIModel):
    id: uuid.UUID
    role: str
    content: str
    evidence: list[dict[str, Any]]
    created_at: datetime
    updated_at: datetime


class ChatSessionResponse(APIModel):
    id: uuid.UUID
    user_id: uuid.UUID
    video_id: uuid.UUID
    created_at: datetime
    updated_at: datetime
    messages: list[ChatMessageResponse] = Field(
        default_factory=list
    )


class ChatSessionSummaryResponse(APIModel):
    id: uuid.UUID
    video_id: uuid.UUID
    created_at: datetime
    updated_at: datetime


class HistoryResponse(APIModel):
    items: list[VideoResponse]
    page: int
    page_size: int


class ErrorBody(APIModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(APIModel):
    error: ErrorBody