import os

os.environ.setdefault("JWT_SECRET", "test-secret-that-is-long-enough-for-jwt-security")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.database import Base, build_engine, get_db
from app.main import create_app


@pytest.fixture
def client(monkeypatch):
    engine = build_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    settings = Settings(database_url="sqlite+pysqlite:///:memory:", redis_url="redis://unused", jwt_secret=os.environ["JWT_SECRET"], rate_limit_enabled=False, ai_provider="local", embedding_provider="hash")
    app = create_app(settings)
    def override_db():
        db = TestingSession()
        try: yield db
        finally: db.close()
    app.dependency_overrides[get_db] = override_db
    monkeypatch.setattr("app.main.enqueue_video_processing", lambda job_id: None)
    with TestClient(app) as test_client:
        yield test_client, TestingSession
    Base.metadata.drop_all(engine)


def register_and_login(client, email: str):
    response = client.post("/api/v1/auth/register", json={"email": email, "password": "this-is-a-strong-password"})
    assert response.status_code == 201
    response = client.post("/api/v1/auth/login", json={"email": email, "password": "this-is-a-strong-password"})
    assert response.status_code == 200
    return response.json()
