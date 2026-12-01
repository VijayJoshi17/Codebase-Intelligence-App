"""Domain errors. The API layer maps these to HTTP status codes."""


class AppError(Exception):
    status_code = 400

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidRepoUrl(AppError):
    status_code = 422


class RepoNotFound(AppError):
    status_code = 404


class RepoNotReady(AppError):
    status_code = 409


class ConfigurationError(AppError):
    status_code = 503


class CloneError(AppError):
    status_code = 502


class RateLimited(AppError):
    """Every configured model is rate-limited; ``retry_after`` (seconds) when the API said."""

    status_code = 429

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class InvalidSignature(AppError):
    status_code = 401
