from .conftest import register_and_login


def headers(tokens): return {"Authorization": f"Bearer {tokens['access_token']}"}


def test_auth_refresh_and_logout(client):
    test_client, _ = client
    tokens = register_and_login(test_client, "first@example.com")
    refreshed = test_client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert refreshed.status_code == 200
    assert refreshed.json()["refresh_token"] != tokens["refresh_token"]
    assert test_client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}).status_code == 401
    assert test_client.post("/api/v1/auth/logout", headers=headers(refreshed.json()), json={"refresh_token": refreshed.json()["refresh_token"]}).status_code == 204


def test_user_b_cannot_read_user_a_video(client):
    test_client, _ = client
    alice = register_and_login(test_client, "alice@example.com")
    created = test_client.post("/api/v1/videos", headers=headers(alice), json={"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert created.status_code == 202
    video_id = created.json()["video"]["id"]
    bob = register_and_login(test_client, "bob@example.com")
    denied = test_client.get(f"/api/v1/videos/{video_id}", headers=headers(bob))
    assert denied.status_code == 404
    assert denied.json()["error"]["code"] == "VIDEO_NOT_FOUND"


def test_duplicate_submission_reuses_processing_job(client):
    test_client, _ = client
    tokens = register_and_login(test_client, "reuse@example.com")
    first = test_client.post("/api/v1/videos", headers=headers(tokens), json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"})
    second = test_client.post("/api/v1/videos", headers=headers(tokens), json={"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert first.status_code == second.status_code == 202
    assert second.json()["reused"] is True
    assert first.json()["job"]["id"] == second.json()["job"]["id"]
