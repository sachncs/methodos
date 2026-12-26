"""Tests for `methodos.service.errors`."""

from __future__ import annotations

import json

import pytest
from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError

from methodos.service.errors import ErrorResponder


class TestErrorResponder:
    @pytest.fixture
    def request_with_id(self) -> Request:
        request = Request({"type": "http", "method": "GET", "path": "/x", "headers": []})
        request.state.request_id = "request-1"
        return request

    def test_payload_keeps_string_detail(self, request_with_id: Request) -> None:
        assert ErrorResponder.payload(request_with_id, "boom", "conflict") == {
            "detail": "boom",
            "code": "conflict",
            "request_id": "request-1",
        }

    def test_payload_encodes_validation_errors(self, request_with_id: Request) -> None:
        payload = ErrorResponder.payload(request_with_id, [{"loc": ("body", 1)}], "invalid")
        assert payload["detail"] == [{"loc": ["body", 1]}]

    @pytest.mark.parametrize("detail", [{"key": "value"}, ["text"], 42])
    def test_payload_hides_other_details(self, request_with_id: Request, detail: object) -> None:
        assert ErrorResponder.payload(request_with_id, detail, "x")["detail"] == "request failed"

    def test_payload_without_request_id(self) -> None:
        request = Request({"type": "http", "method": "GET", "path": "/x", "headers": []})
        assert ErrorResponder.payload(request, "boom", "x")["request_id"] == "unknown"

    async def test_unknown_status_uses_generic_code(self, request_with_id: Request) -> None:
        response = await ErrorResponder().http_exception(
            request_with_id, HTTPException(status_code=418, headers={"x-extra": "1"})
        )
        assert response.status_code == 418
        assert response.headers["x-extra"] == "1"
        assert json.loads(bytes(response.body))["code"] == "request_failed"

    async def test_validation_errors_are_invalid_requests(self, request_with_id: Request) -> None:
        response = await ErrorResponder().validation_error(
            request_with_id, RequestValidationError([{"loc": ("query",), "msg": "bad"}])
        )
        assert response.status_code == 422
        assert json.loads(bytes(response.body))["code"] == "invalid_request"

    async def test_unhandled_errors_hide_details(self, request_with_id: Request) -> None:
        response = await ErrorResponder().unhandled(request_with_id, RuntimeError("secret"))
        assert response.status_code == 500
        assert json.loads(bytes(response.body)) == {
            "detail": "internal server error",
            "code": "internal_error",
            "request_id": "request-1",
        }
