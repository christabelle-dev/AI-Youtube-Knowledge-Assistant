from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import JobStatus, RefreshToken, User, UserVideoHistory, Video, VideoProcessingJob


class UserRepository:
    def __init__(self, db: Session): self.db = db
    def by_email(self, email: str) -> User | None: return self.db.scalar(select(User).where(User.email == email.lower()))
    def by_id(self, user_id: str) -> User | None: return self.db.get(User, user_id)
    def create(self, email: str, password_hash: str) -> User:
        user = User(email=email.lower(), password_hash=password_hash); self.db.add(user); self.db.flush(); return user


class TokenRepository:
    def __init__(self, db: Session): self.db = db
    def active_by_hash(self, token_hash: str) -> RefreshToken | None:
        return self.db.scalar(select(RefreshToken).where(RefreshToken.token_hash == token_hash, RefreshToken.revoked_at.is_(None)))
    def revoke(self, token: RefreshToken) -> None:
        from datetime import UTC, datetime
        token.revoked_at = datetime.now(UTC)


class VideoRepository:
    def __init__(self, db: Session): self.db = db
    def by_youtube_id(self, youtube_video_id: str) -> Video | None: return self.db.scalar(select(Video).where(Video.youtube_video_id == youtube_video_id))
    def by_id(self, video_id: str) -> Video | None: return self.db.get(Video, video_id)
    def create(self, youtube_video_id: str, canonical_url: str) -> Video:
        video = Video(youtube_video_id=youtube_video_id, canonical_url=canonical_url); self.db.add(video); self.db.flush(); return video
    def grant_history(self, user_id: str, video_id: str) -> UserVideoHistory:
        link = self.db.scalar(select(UserVideoHistory).where(UserVideoHistory.user_id == user_id, UserVideoHistory.video_id == video_id))
        if link: return link
        link = UserVideoHistory(user_id=user_id, video_id=video_id); self.db.add(link); self.db.flush(); return link
    def user_can_access(self, user_id: str, video_id: str) -> bool:
        return self.db.scalar(select(UserVideoHistory.id).where(UserVideoHistory.user_id == user_id, UserVideoHistory.video_id == video_id)) is not None
    def remove_history(self, user_id: str, video_id: str) -> bool:
        link = self.db.scalar(select(UserVideoHistory).where(UserVideoHistory.user_id == user_id, UserVideoHistory.video_id == video_id))
        if not link: return False
        self.db.delete(link); return True
    def history(self, user_id: str, offset: int, limit: int) -> list[Video]:
        return list(self.db.scalars(select(Video).join(UserVideoHistory).where(UserVideoHistory.user_id == user_id).order_by(UserVideoHistory.created_at.desc()).offset(offset).limit(limit)))


class JobRepository:
    def __init__(self, db: Session): self.db = db
    def active_for_video(self, video_id: str) -> VideoProcessingJob | None:
        return self.db.scalar(select(VideoProcessingJob).where(VideoProcessingJob.video_id == video_id, VideoProcessingJob.status.in_([JobStatus.QUEUED, JobStatus.PROCESSING])).order_by(VideoProcessingJob.created_at.desc()))
    def latest_for_video(self, video_id: str) -> VideoProcessingJob | None:
        return self.db.scalar(select(VideoProcessingJob).where(VideoProcessingJob.video_id == video_id).order_by(VideoProcessingJob.created_at.desc()))
    def create(self, video_id: str, user_id: str) -> VideoProcessingJob:
        job = VideoProcessingJob(video_id=video_id, submitted_by_id=user_id); self.db.add(job); self.db.flush(); return job
