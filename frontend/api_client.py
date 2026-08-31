from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


class APIError(Exception):
    """Raised when the backend returns an error response."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class APIClient:
    """Small HTTP client used by the Streamlit frontend."""

    base_url: str
    access_token: str | None = None
    timeout_seconds: int = 60

    def _request(
        self,
        method: str,
        path: str,
        *,
        data: dict[str, Any] | None = None,
    ) -> Any:
        """Send a request to the FastAPI backend and handle errors."""

        headers = (
            {
                "Authorization": f"Bearer {self.access_token}"
            }
            if self.access_token
            else {}
        )

        url = (
            f"{self.base_url.rstrip('/')}{path}"
        )

        try:
            response = requests.request(
                method,
                url,
                json=data,
                headers=headers,
                timeout=self.timeout_seconds,
            )

        except requests.Timeout as exc:
            raise APIError(
                "The backend request timed out. "
                "The server may still be processing the request."
            ) from exc

        except requests.ConnectionError as exc:
            raise APIError(
                "Unable to connect to the backend. "
                "Confirm that the backend is running."
            ) from exc

        except requests.RequestException as exc:
            raise APIError(
                "The request to the backend failed."
            ) from exc

        if response.status_code >= 400:
            try:
                body = response.json()

                if (
                    isinstance(body, dict)
                    and "error" in body
                ):
                    error_body = body["error"]

                    if isinstance(
                        error_body,
                        dict,
                    ):
                        message = error_body.get(
                            "message",
                            "The backend rejected the request.",
                        )
                    else:
                        message = str(
                            error_body
                        )

                elif (
                    isinstance(body, dict)
                    and "detail" in body
                ):
                    detail = body["detail"]

                    if isinstance(
                        detail,
                        list,
                    ):
                        messages = []

                        for error in detail:
                            if isinstance(
                                error,
                                dict,
                            ):
                                location = error.get(
                                    "loc",
                                    [],
                                )

                                error_message = error.get(
                                    "msg",
                                    "Invalid request.",
                                )

                                if location:
                                    location_text = (
                                        " → ".join(
                                            str(item)
                                            for item in location
                                        )
                                    )

                                    messages.append(
                                        f"{location_text}: "
                                        f"{error_message}"
                                    )

                                else:
                                    messages.append(
                                        str(
                                            error_message
                                        )
                                    )

                            else:
                                messages.append(
                                    str(error)
                                )

                        message = (
                            "; ".join(messages)
                            if messages
                            else "Request validation failed."
                        )

                    else:
                        message = str(
                            detail
                        )

                else:
                    message = str(
                        body
                    )

            except (
                ValueError,
                TypeError,
            ):
                message = (
                    response.text.strip()
                    or "The backend rejected the request."
                )

            raise APIError(
                message,
                response.status_code,
            )

        if response.status_code == 204:
            return None

        return response.json()

    def register(
        self,
        email: str,
        password: str,
    ) -> Any:
        """Create a new user account."""

        return self._request(
            "POST",
            "/api/v1/auth/register",
            data={
                "email": email,
                "password": password,
            },
        )

    def login(
        self,
        email: str,
        password: str,
    ) -> Any:
        """Authenticate a user and return access/refresh tokens."""

        return self._request(
            "POST",
            "/api/v1/auth/login",
            data={
                "email": email,
                "password": password,
            },
        )

    def logout(
        self,
        refresh_token: str,
    ) -> Any:
        """Revoke the current refresh token."""

        return self._request(
            "POST",
            "/api/v1/auth/logout",
            data={
                "refresh_token": refresh_token,
            },
        )

    def submit_video(
        self,
        url: str,
    ) -> Any:
        """Submit a YouTube video for processing."""

        return self._request(
            "POST",
            "/api/v1/videos",
            data={
                "url": url,
            },
        )

    def list_history(self) -> Any:
        """Return the authenticated user's video history."""

        return self._request(
            "GET",
            "/api/v1/history",
        )

    def get_job(
        self,
        job_id: str,
    ) -> Any:
        """Return processing status for a video job."""

        return self._request(
            "GET",
            f"/api/v1/jobs/{job_id}",
        )

    def get_summary(
        self,
        video_id: str,
    ) -> Any:
        """Return the generated summary for a video."""

        return self._request(
            "GET",
            f"/api/v1/videos/{video_id}/summary",
        )

    def create_chat(
        self,
        video_id: str,
    ) -> Any:
        """Create a new chat session for a video."""

        return self._request(
            "POST",
            f"/api/v1/videos/{video_id}/chats",
        )

    def list_chats(
        self,
        video_id: str,
    ) -> Any:
        """Return all chat sessions for a video."""

        return self._request(
            "GET",
            f"/api/v1/videos/{video_id}/chats",
        )

    def get_chat(
        self,
        session_id: str,
    ) -> Any:
        """Load a complete chat session and its messages."""

        return self._request(
            "GET",
            f"/api/v1/chats/{session_id}",
        )

    def delete_chat(
        self,
        session_id: str,
    ) -> Any:
        """Delete a chat session and its messages."""

        return self._request(
            "DELETE",
            f"/api/v1/chats/{session_id}",
        )

    def ask(
        self,
        video_id: str,
        question: str,
        session_id: str | None = None,
    ) -> Any:
        """Ask a question about a processed video."""

        data: dict[str, Any] = {
            "question": question,
        }

        if session_id:
            data["session_id"] = session_id

        return self._request(
            "POST",
            f"/api/v1/videos/{video_id}/questions",
            data=data,
        )

    def delete_history(
        self,
        video_id: str,
    ) -> Any:
        """Remove a video from the authenticated user's history."""

        return self._request(
            "DELETE",
            f"/api/v1/history/{video_id}",
        )