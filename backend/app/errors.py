from __future__ import annotations


class AppError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class ProviderError(AppError):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(code, message, 503)
        self.retryable = retryable
