"""The stable error envelope and the exception handlers that produce it.

Every failure, including validation errors and unexpected exceptions, is
returned as `{"detail": ..., "code": ..., "request_id": ...}`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from methodos.service.metrics import AUTH_FAILURES

__all__ = [
    "ErrorResponder",
]

logger = structlog.get_logger(__name__)


class ErrorResponder:
    """Builds error envelopes and handles exceptions raised by routes.

    Attributes:
        CODES: Stable error code of each HTTP status.
    """

    CODES: ClassVar[Mapping[int, str]] = {
        401: "unauthorized",
        403: "forbidden",
        400: "invalid_request",
        404: "not_found",
        409: "conflict",
        422: "invalid_request",
        428: "precondition_required",
        429: "rate_limited",
        413: "request_too_large",
        501: "not_implemented",
        503: "unavailable",
    }

    @staticmethod
    def payload(request: Request, detail: object, code: str) -> dict[str, object]:
        """Build the documented error envelope without leaking internals.

        Args:
            request: The failed request.
            detail: A message or a list of validation error objects; anything
                else is replaced by a generic message.
            code: Stable error code.

        Returns:
            The JSON-serializable envelope.
        """
        safe_detail: str | list[dict[str, object]]
        if isinstance(detail, str):
            safe_detail = detail
        elif isinstance(detail, list) and all(isinstance(item, dict) for item in detail):
            encoded_detail = jsonable_encoder(detail)
            safe_detail = (
                encoded_detail
                if isinstance(encoded_detail, list)
                and all(isinstance(item, dict) for item in encoded_detail)
                else "request failed"
            )
        else:
            safe_detail = "request failed"
        return {
            "detail": safe_detail,
            "code": code,
            "request_id": getattr(request.state, "request_id", "unknown"),
        }

    def response(
        self,
        request: Request,
        status_code: int,
        detail: object,
        code: str,
        headers: Mapping[str, str] | None = None,
    ) -> JSONResponse:
        """Return an error envelope response.

        Args:
            request: The failed request.
            status_code: HTTP status.
            detail: Message or validation errors.
            code: Stable error code.
            headers: Extra response headers.

        Returns:
            The JSON response.
        """
        return JSONResponse(
            status_code=status_code,
            content=self.payload(request, detail, code),
            headers=dict(headers) if headers else None,
        )

    async def http_exception(self, request: Request, exc: HTTPException) -> JSONResponse:
        """Return HTTP errors using the stable application envelope.

        Args:
            request: The failed request.
            exc: The raised HTTP exception.

        Returns:
            The error response; 401 and 403 also count as auth failures.
        """
        code = self.CODES.get(exc.status_code, "request_failed")
        if exc.status_code in {401, 403}:
            AUTH_FAILURES.labels(code).inc()
        return self.response(request, exc.status_code, exc.detail, code, exc.headers)

    async def validation_error(self, request: Request, exc: RequestValidationError) -> JSONResponse:
        """Return Pydantic/FastAPI validation failures in the same envelope.

        Args:
            request: The failed request.
            exc: The validation error.

        Returns:
            A 422 response listing the validation errors.
        """
        return self.response(request, 422, exc.errors(), "invalid_request")

    async def unhandled(self, request: Request, exc: Exception) -> JSONResponse:
        """Hide implementation details while preserving a correlated log.

        Args:
            request: The failed request.
            exc: The unexpected exception.

        Returns:
            A generic 500 response.
        """
        logger.exception(
            "request_failed_unexpectedly",
            request_id=getattr(request.state, "request_id", "unknown"),
            path=request.url.path,
            exc_info=exc,
        )
        return self.response(request, 500, "internal server error", "internal_error")

    def install(self, app: FastAPI) -> None:
        """Register the handlers on `app`.

        Args:
            app: The application.
        """
        app.exception_handler(HTTPException)(self.http_exception)
        app.exception_handler(RequestValidationError)(self.validation_error)
        app.exception_handler(Exception)(self.unhandled)
