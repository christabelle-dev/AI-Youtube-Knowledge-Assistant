from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from .config import Settings, get_settings
from .database import get_db
from .models import User
from .repositories import UserRepository

bearer = HTTPBearer(auto_error=False)


class InMemoryRateLimiter:
    """Only for tests; deployment uses the Redis limiter below."""
    def __init__(self): self._events: dict[str, deque[float]] = defaultdict(deque)
    async def check(self, key: str, limit: int, window_seconds: int = 60) -> bool:
        now, events = time.monotonic(), self._events[key]
        while events and events[0] <= now - window_seconds: events.popleft()
        if len(events) >= limit: return False
        events.append(now); return True


class RedisRateLimiter:
    def __init__(self, redis): self.redis = redis
    async def check(self, key: str, limit: int, window_seconds: int = 60) -> bool:
        bucket = f"rate:{key}:{int(time.time() // window_seconds)}"
        count = await self.redis.incr(bucket)
        if count == 1: await self.redis.expire(bucket, window_seconds + 1)
        return count <= limit


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db), settings: Settings = Depends(get_settings)) -> User:
    if not credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication is required.", headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = jwt.decode(credentials.credentials, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
        if payload.get("type") != "access": raise jwt.InvalidTokenError()
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired access token.", headers={"WWW-Authenticate": "Bearer"}) from exc
    user = UserRepository(db).by_id(payload.get("sub", ""))
    if not user or not user.is_active: raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User is not active.")
    return user


async def enforce_rate_limit(request: Request, bucket: str, limit: int, user: User | None = None) -> None:
    settings: Settings = request.app.state.settings
    if not settings.rate_limit_enabled: return
    identity = str(user.id) if user else (request.client.host if request.client else "unknown")
    if not await request.app.state.rate_limiter.check(f"{bucket}:{identity}", limit):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again shortly.")
