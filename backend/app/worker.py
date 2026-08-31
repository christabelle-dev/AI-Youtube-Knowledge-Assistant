from __future__ import annotations

from redis import Redis
from rq import Queue, Retry

from .config import get_settings
from .database import SessionLocal
from .services import ProcessingService, YouTubeService, build_ai_provider, build_embedding_provider


def enqueue_video_processing(job_id: str) -> None:
    settings = get_settings()
    redis = Redis.from_url(settings.redis_url)
    Queue("video-processing", connection=redis).enqueue(process_video_job, job_id, retry=Retry(max=2, interval=[30, 120]), job_timeout="30m")


def process_video_job(job_id: str) -> None:
    settings = get_settings()
    db = SessionLocal()
    try:
        ProcessingService(db, settings, YouTubeService(settings), build_ai_provider(settings), build_embedding_provider(settings)).process(job_id)
    finally:
        db.close()
