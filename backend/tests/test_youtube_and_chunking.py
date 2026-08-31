import pytest

from app.errors import AppError
from app.services import TranscriptSegment, YouTubeService, chunk_transcript


def test_extracts_supported_youtube_urls():
    assert YouTubeService.extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert YouTubeService.extract_video_id("https://youtu.be/dQw4w9WgXcQ?t=1") == "dQw4w9WgXcQ"
    assert YouTubeService.extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"


def test_rejects_non_youtube_url():
    with pytest.raises(AppError) as exc: YouTubeService.extract_video_id("https://example.com/watch?v=dQw4w9WgXcQ")
    assert exc.value.code == "INVALID_YOUTUBE_URL"


def test_chunking_preserves_timestamps():
    chunks = chunk_transcript([TranscriptSegment("first segment", 10, 12), TranscriptSegment("second segment", 12, 16), TranscriptSegment("third segment", 16, 20)], target_chars=25, overlap_segments=1)
    assert chunks[0].start_seconds == 10
    assert chunks[-1].end_seconds == 20
    assert all(chunk.start_seconds <= chunk.end_seconds for chunk in chunks)
