from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from .config import Settings, get_settings
from .database import SessionLocal, get_db
from .dependencies import (
    InMemoryRateLimiter,
    RedisRateLimiter,
    current_user,
    enforce_rate_limit,
)
from .errors import AppError
from .models import (
    ChatMessage,
    ChatSession,
    Summary,
    User,
    VideoProcessingJob,
)
from .repositories import JobRepository, VideoRepository
from .schemas import (
    AnswerResponse,
    ChatMessageResponse,
    ChatSessionResponse,
    ChatSessionSummaryResponse,
    ErrorResponse,
    EvidenceResponse,
    HistoryResponse,
    JobResponse,
    LoginRequest,
    QuestionRequest,
    RefreshRequest,
    RegisterRequest,
    SummaryResponse,
    TokenResponse,
    UserResponse,
    VideoResponse,
    VideoSubmission,
    VideoSubmissionResponse,
)
from .services import (
    AuthService,
    QuestionService,
    VideoSubmissionService,
    build_ai_provider,
    build_embedding_provider,
)
from .security import hash_refresh_token
from .worker import enqueue_video_processing


logger = logging.getLogger(__name__)


def error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": getattr(
                    request.state,
                    "request_id",
                    "unknown",
                ),
            }
        },
    )


def create_app(
    settings: Settings | None = None,
) -> FastAPI:

    config = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        app.state.settings = config
        app.state.ai_provider = None
        app.state.embedding_provider = None

        if config.rate_limit_enabled:
            redis = Redis.from_url(
                config.redis_url,
                decode_responses=True,
            )

            app.state.redis = redis
            app.state.rate_limiter = (
                RedisRateLimiter(redis)
            )

        else:
            app.state.redis = None
            app.state.rate_limiter = (
                InMemoryRateLimiter()
            )

        try:
            logger.info(
                "initializing_ai_provider"
            )

            app.state.ai_provider = (
                build_ai_provider(config)
            )

            logger.info(
                "initializing_embedding_provider"
            )

            app.state.embedding_provider = (
                build_embedding_provider(
                    config
                )
            )

            logger.info(
                "providers_initialized"
            )

        except Exception:
            logger.exception(
                "provider_initialization_failed"
            )

            if app.state.redis:
                await app.state.redis.aclose()

            raise

        yield

        if app.state.redis:
            await app.state.redis.aclose()

    app = FastAPI(
        title=config.app_name,
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    app.dependency_overrides[
        get_settings
    ] = lambda: config

    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origin_list,
        allow_credentials=True,
        allow_methods=[
            "GET",
            "POST",
            "DELETE",
        ],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Request-ID",
        ],
    )

    @app.middleware("http")
    async def request_context(
        request: Request,
        call_next,
    ):
        request.state.request_id = (
            request.headers.get(
                "X-Request-ID",
                str(uuid.uuid4()),
            )
        )

        content_length = request.headers.get(
            "content-length"
        )

        if (
            content_length
            and int(content_length)
            > config.request_max_bytes
        ):
            logger.warning(
                "request_too_large request_id=%s path=%s",
                request.state.request_id,
                request.url.path,
            )

            return error_response(
                request,
                413,
                "REQUEST_TOO_LARGE",
                "Request body exceeds the allowed size.",
            )

        started = time.perf_counter()

        response = await call_next(request)

        response.headers[
            "X-Request-ID"
        ] = request.state.request_id

        logger.info(
            "request_completed",
            extra={
                "request_id": request.state.request_id,
                "path": request.url.path,
                "method": request.method,
                "status": response.status_code,
                "duration_ms": round(
                    (
                        time.perf_counter()
                        - started
                    )
                    * 1000,
                    2,
                ),
            },
        )

        return response

    @app.exception_handler(AppError)
    async def app_error_handler(
        request: Request,
        exc: AppError,
    ):
        logger.warning(
            "application_error",
            extra={
                "request_id": getattr(
                    request.state,
                    "request_id",
                    "unknown",
                ),
                "path": request.url.path,
                "method": request.method,
                "code": exc.code,
                "status_code": exc.status_code,
                "message": exc.message,
            },
        )

        return error_response(
            request,
            exc.status_code,
            exc.code,
            exc.message,
        )

    @app.exception_handler(HTTPException)
    async def http_error_handler(
        request: Request,
        exc: HTTPException,
    ):
        message = (
            exc.detail
            if isinstance(exc.detail, str)
            else "Request failed."
        )

        logger.warning(
            "http_exception",
            extra={
                "request_id": getattr(
                    request.state,
                    "request_id",
                    "unknown",
                ),
                "path": request.url.path,
                "status_code": exc.status_code,
            },
        )

        return error_response(
            request,
            exc.status_code,
            "HTTP_ERROR",
            message,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request,
        exc: RequestValidationError,
    ):
        logger.warning(
            "validation_error",
            extra={
                "request_id": getattr(
                    request.state,
                    "request_id",
                    "unknown",
                ),
                "path": request.url.path,
                "errors": exc.errors(),
            },
        )

        return error_response(
            request,
            422,
            "VALIDATION_ERROR",
            "Request validation failed.",
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(
        request: Request,
        exc: Exception,
    ):
        logger.exception(
            "unhandled_exception",
            extra={
                "request_id": getattr(
                    request.state,
                    "request_id",
                    "unknown",
                ),
                "path": request.url.path,
                "method": request.method,
            },
        )

        return error_response(
            request,
            500,
            "INTERNAL_ERROR",
            "An unexpected error occurred.",
        )

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(
        request: Request,
    ):
        try:
            with SessionLocal() as db:
                db.execute(
                    text("SELECT 1")
                )

            if request.app.state.redis:
                await request.app.state.redis.ping()

            if (
                request.app.state.ai_provider
                is None
                or request.app.state.embedding_provider
                is None
            ):
                return error_response(
                    request,
                    503,
                    "PROVIDERS_NOT_READY",
                    "AI providers are not ready.",
                )

        except Exception:
            logger.exception(
                "readiness_check_failed"
            )

            return error_response(
                request,
                503,
                "NOT_READY",
                "Required dependencies are unavailable.",
            )

        return {"status": "ready"}

    @app.post(
        f"{config.api_prefix}/auth/register",
        response_model=UserResponse,
        status_code=201,
        responses={
            409: {
                "model": ErrorResponse
            }
        },
    )
    async def register(
        payload: RegisterRequest,
        request: Request,
        db: Session = Depends(get_db),
    ):
        await enforce_rate_limit(
            request,
            "auth",
            config.auth_rate_limit,
        )

        return AuthService(
            db,
            config,
        ).register(
            payload.email,
            payload.password,
        )

    @app.post(
        f"{config.api_prefix}/auth/login",
        response_model=TokenResponse,
    )
    async def login(
        payload: LoginRequest,
        request: Request,
        db: Session = Depends(get_db),
    ):
        await enforce_rate_limit(
            request,
            "auth",
            config.auth_rate_limit,
        )

        access, refresh, user = (
            AuthService(
                db,
                config,
            ).login(
                payload.email,
                payload.password,
            )
        )

        return TokenResponse(
            access_token=access,
            refresh_token=refresh,
            user=user,
        )

    @app.post(
        f"{config.api_prefix}/auth/refresh",
        response_model=TokenResponse,
    )
    async def refresh(
        payload: RefreshRequest,
        request: Request,
        db: Session = Depends(get_db),
    ):
        await enforce_rate_limit(
            request,
            "auth",
            config.auth_rate_limit,
        )

        (
            access,
            refresh_token,
            user,
        ) = AuthService(
            db,
            config,
        ).refresh(
            payload.refresh_token
        )

        return TokenResponse(
            access_token=access,
            refresh_token=refresh_token,
            user=user,
        )

    @app.post(
        f"{config.api_prefix}/auth/logout",
        status_code=204,
    )
    async def logout(
        payload: RefreshRequest,
        user: User = Depends(
            current_user
        ),
        db: Session = Depends(get_db),
    ):
        service = AuthService(
            db,
            config,
        )

        token = service.tokens.active_by_hash(
            hash_refresh_token(
                payload.refresh_token
            )
        )

        if (
            token
            and token.user_id != user.id
        ):
            raise AppError(
                "INVALID_REFRESH_TOKEN",
                "Invalid refresh token.",
                401,
            )

        service.logout(
            payload.refresh_token
        )

        return Response(
            status_code=204
        )

    @app.get(
        f"{config.api_prefix}/auth/me",
        response_model=UserResponse,
    )
    async def me(
        user: User = Depends(current_user),
    ):
        return user

    def owned_video(
        db: Session,
        user: User,
        video_id: str,
    ):
        repository = VideoRepository(db)

        video = repository.by_id(
            video_id
        )

        if (
            not video
            or not repository.user_can_access(
                user.id,
                video_id,
            )
        ):
            raise AppError(
                "VIDEO_NOT_FOUND",
                "The requested video could not be found.",
                404,
            )

        return video

    def ai_services(
        request: Request,
    ):
        if (
            request.app.state.ai_provider
            is None
        ):
            raise AppError(
                "AI_PROVIDER_NOT_READY",
                "The AI provider is not ready.",
                503,
            )

        if (
            request.app.state.embedding_provider
            is None
        ):
            raise AppError(
                "EMBEDDING_PROVIDER_NOT_READY",
                "The embedding provider is not ready.",
                503,
            )

        return (
            request.app.state.ai_provider,
            request.app.state.embedding_provider,
        )

    @app.post(
        f"{config.api_prefix}/videos",
        response_model=VideoSubmissionResponse,
        status_code=202,
    )
    async def submit_video(
        payload: VideoSubmission,
        request: Request,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        await enforce_rate_limit(
            request,
            "video",
            config.video_rate_limit,
            user,
        )

        video, job, created = (
            VideoSubmissionService(
                db,
                config,
            ).submit(
                str(user.id),
                str(payload.url),
            )
        )

        if job and created:
            try:
                enqueue_video_processing(
                    str(job.id)
                )

            except Exception as exc:
                logger.exception(
                    "queue_enqueue_failed",
                    extra={
                        "job_id": str(job.id)
                    },
                )

                raise AppError(
                    "QUEUE_UNAVAILABLE",
                    (
                        "The processing queue is "
                        "temporarily unavailable; "
                        "the job remains queued."
                    ),
                    503,
                ) from exc

        return VideoSubmissionResponse(
            video=video,
            job=job,
            reused=not created,
        )

    @app.get(
        f"{config.api_prefix}/videos",
        response_model=HistoryResponse,
    )
    async def videos(
        page: int = 1,
        page_size: int = 20,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        if (
            page < 1
            or not 1 <= page_size <= 100
        ):
            raise AppError(
                "INVALID_PAGINATION",
                (
                    "page must be positive and "
                    "page_size must be between "
                    "1 and 100."
                ),
                422,
            )

        return HistoryResponse(
            items=VideoRepository(
                db
            ).history(
                user.id,
                (page - 1) * page_size,
                page_size,
            ),
            page=page,
            page_size=page_size,
        )

    @app.get(
        f"{config.api_prefix}/videos/{{video_id}}",
        response_model=VideoResponse,
    )
    async def video(
        video_id: str,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        return owned_video(
            db,
            user,
            video_id,
        )

    @app.delete(
        f"{config.api_prefix}/videos/{{video_id}}",
        status_code=204,
    )
    async def delete_video(
        video_id: str,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        removed = VideoRepository(
            db
        ).remove_history(
            user.id,
            video_id,
        )

        if not removed:
            raise AppError(
                "VIDEO_NOT_FOUND",
                "The requested video could not be found.",
                404,
            )

        db.commit()

        return Response(
            status_code=204
        )

    @app.get(
        f"{config.api_prefix}/jobs/{{job_id}}",
        response_model=JobResponse,
    )
    async def job(
        job_id: str,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        result = db.get(
            VideoProcessingJob,
            job_id,
        )

        if (
            not result
            or not VideoRepository(
                db
            ).user_can_access(
                user.id,
                result.video_id,
            )
        ):
            raise AppError(
                "JOB_NOT_FOUND",
                "The requested job could not be found.",
                404,
            )

        return result

    @app.get(
        f"{config.api_prefix}/videos/{{video_id}}/summary",
        response_model=SummaryResponse,
    )
    async def summary(
        video_id: str,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        owned_video(
            db,
            user,
            video_id,
        )

        result = (
            db.query(Summary)
            .filter(
                Summary.video_id
                == video_id
            )
            .one_or_none()
        )

        if not result:
            raise AppError(
                "SUMMARY_NOT_READY",
                "The video summary is not ready.",
                409,
            )

        return result

    @app.post(
        f"{config.api_prefix}/videos/{{video_id}}/chats",
        response_model=ChatSessionSummaryResponse,
        status_code=201,
    )
    async def create_chat(
        video_id: str,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        owned_video(
            db,
            user,
            video_id,
        )

        session = ChatSession(
            user_id=user.id,
            video_id=video_id,
        )

        db.add(session)
        db.commit()
        db.refresh(session)

        logger.info(
            "chat_session_created",
            extra={
                "user_id": str(user.id),
                "video_id": video_id,
                "session_id": str(session.id),
            },
        )

        return ChatSessionSummaryResponse(
            id=session.id,
            video_id=session.video_id,
            created_at=session.created_at,
            updated_at=session.updated_at,
        )

    @app.get(
        f"{config.api_prefix}/videos/{{video_id}}/chats",
        response_model=list[ChatSessionSummaryResponse],
    )
    async def list_chats(
        video_id: str,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        owned_video(
            db,
            user,
            video_id,
        )

        sessions = db.scalars(
            select(ChatSession)
            .where(
                ChatSession.user_id
                == user.id,
                ChatSession.video_id
                == video_id,
            )
            .order_by(
                ChatSession.updated_at.desc(),
                ChatSession.created_at.desc(),
            )
        ).all()

        return [
            ChatSessionSummaryResponse(
                id=session.id,
                video_id=session.video_id,
                created_at=session.created_at,
                updated_at=session.updated_at,
            )
            for session in sessions
        ]

    @app.get(
        f"{config.api_prefix}/chats/{{session_id}}",
        response_model=ChatSessionResponse,
    )
    async def get_chat(
        session_id: str,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        session = db.scalar(
            select(ChatSession)
            .where(
                ChatSession.id
                == session_id,
                ChatSession.user_id
                == user.id,
            )
        )

        if not session:
            raise AppError(
                "CHAT_SESSION_NOT_FOUND",
                "The requested chat session could not be found.",
                404,
            )

        messages = db.scalars(
            select(ChatMessage)
            .where(
                ChatMessage.session_id
                == session.id,
            )
            .order_by(
                ChatMessage.created_at.asc()
            )
        ).all()

        return ChatSessionResponse(
            id=session.id,
            user_id=session.user_id,
            video_id=session.video_id,
            created_at=session.created_at,
            updated_at=session.updated_at,
            messages=[
                ChatMessageResponse(
                    id=message.id,
                    role=message.role,
                    content=message.content,
                    evidence=message.evidence or [],
                    created_at=message.created_at,
                    updated_at=message.updated_at,
                )
                for message in messages
            ],
        )

    @app.delete(
        f"{config.api_prefix}/chats/{{session_id}}",
        status_code=204,
    )
    async def delete_chat(
        session_id: str,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        session = db.scalar(
            select(ChatSession)
            .where(
                ChatSession.id
                == session_id,
                ChatSession.user_id
                == user.id,
            )
        )

        if not session:
            raise AppError(
                "CHAT_SESSION_NOT_FOUND",
                "The requested chat session could not be found.",
                404,
            )

        db.delete(session)
        db.commit()

        logger.info(
            "chat_session_deleted",
            extra={
                "user_id": str(user.id),
                "session_id": session_id,
            },
        )

        return Response(
            status_code=204
        )

    @app.post(
        f"{config.api_prefix}/videos/{{video_id}}/questions",
        response_model=AnswerResponse,
    )
    async def question(
        video_id: str,
        payload: QuestionRequest,
        request: Request,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        logger.info(
            "question_request_started",
            extra={
                "request_id": getattr(
                    request.state,
                    "request_id",
                    "unknown",
                ),
                "user_id": str(user.id),
                "video_id": video_id,
                "question_length": len(
                    payload.question
                ),
                "session_id": (
                    str(payload.session_id)
                    if payload.session_id
                    else None
                ),
            },
        )

        await enforce_rate_limit(
            request,
            "question",
            config.question_rate_limit,
            user,
        )

        owned_video(
            db,
            user,
            video_id,
        )

        if payload.session_id:
            session = db.scalar(
                select(ChatSession)
                .where(
                    ChatSession.id
                    == payload.session_id,
                    ChatSession.user_id
                    == user.id,
                    ChatSession.video_id
                    == video_id,
                )
            )

            if not session:
                raise AppError(
                    "CHAT_SESSION_NOT_FOUND",
                    "The requested chat session could not be found.",
                    404,
                )

        else:
            session = ChatSession(
                user_id=user.id,
                video_id=video_id,
            )

            db.add(session)
            db.flush()

        ai, embeddings = ai_services(
            request
        )

        logger.info(
            "question_processing_started",
            extra={
                "request_id": getattr(
                    request.state,
                    "request_id",
                    "unknown",
                ),
                "video_id": video_id,
                "session_id": str(session.id),
                "ai_provider": type(
                    ai
                ).__name__,
                "ai_model": getattr(
                    ai,
                    "model_name",
                    "unknown",
                ),
                "embedding_provider": type(
                    embeddings
                ).__name__,
            },
        )

        answer, sources, insufficient = (
            QuestionService(
                db,
                config,
                ai,
                embeddings,
            ).answer(
                str(user.id),
                video_id,
                payload.question,
                session_id=str(session.id),
            )
        )

        logger.info(
            "question_processing_completed",
            extra={
                "request_id": getattr(
                    request.state,
                    "request_id",
                    "unknown",
                ),
                "video_id": video_id,
                "session_id": str(session.id),
                "source_count": len(
                    sources
                ),
                "insufficient_evidence": insufficient,
            },
        )

        return AnswerResponse(
            answer=answer,
            insufficient_evidence=insufficient,
            session_id=session.id,
            sources=[
                EvidenceResponse(
                    timestamp_seconds=source.start_seconds,
                    text=source.text,
                    score=source.score,
                )
                for source in sources
            ],
        )

    @app.get(
        f"{config.api_prefix}/history",
        response_model=HistoryResponse,
    )
    async def history(
        page: int = 1,
        page_size: int = 20,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        return await videos(
            page,
            page_size,
            user,
            db,
        )

    @app.get(
        f"{config.api_prefix}/history/{{video_id}}",
        response_model=VideoResponse,
    )
    async def history_item(
        video_id: str,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        return owned_video(
            db,
            user,
            video_id,
        )

    @app.delete(
        f"{config.api_prefix}/history/{{video_id}}",
        status_code=204,
    )
    async def delete_history(
        video_id: str,
        user: User = Depends(current_user),
        db: Session = Depends(get_db),
    ):
        return await delete_video(
            video_id,
            user,
            db,
        )

    return app


app = create_app()