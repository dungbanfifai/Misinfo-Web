"""The error type every back-end module raises; main.py turns it into {"error": CODE, "detail": message}."""


class ApiError(Exception):
    """An error we expect (bad input, model not ready, not found, website failed), with its HTTP status."""
    def __init__(self, status: int, code: str, detail: str):
        super().__init__(detail)
        self.status, self.code, self.detail = status, code, detail
