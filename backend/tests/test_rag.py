from app.models import TranscriptChunk, User, UserVideoHistory, Video
from app.services import LocalAIProvider, QuestionService, HashEmbeddingProvider


def test_unrelated_question_returns_insufficient_evidence(client):
    _, Session = client
    db = Session()
    try:
        user = User(email="rag@example.com", password_hash="hash")
        video = Video(youtube_video_id="dQw4w9WgXcQ", canonical_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        db.add_all([user, video]); db.flush(); db.add(UserVideoHistory(user_id=user.id, video_id=video.id))
        embedding = HashEmbeddingProvider().embed_one("The speaker explains relational database indexing and query plans.")
        db.add(TranscriptChunk(video_id=video.id, chunk_index=0, text="The speaker explains relational database indexing and query plans.", start_seconds=30, end_seconds=42, embedding=embedding)); db.commit()
        service = QuestionService(db, type("Settings", (), {"retrieval_min_score": 0.32})(), LocalAIProvider(), HashEmbeddingProvider())
        answer, sources, insufficient = service.answer(str(user.id), str(video.id), "How should I bake a chocolate cake?")
        assert insufficient is True
        assert sources == []
        assert "couldn't find enough" in answer
    finally: db.close()
