"""Tests for `methodos.domain.text`."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from methodos.domain.text import TokenTail


class TestTokenTail:
    def test_rejects_negative_budget(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            TokenTail(max_tokens=-1)

    def test_zero_budget_is_empty(self) -> None:
        assert TokenTail(max_tokens=0).truncate("hello world") == ""

    def test_short_text_is_unchanged(self) -> None:
        text = "x" * 40
        assert TokenTail(max_tokens=100).truncate(text) == text
        assert TokenTail(max_tokens=10).truncate(text) == text

    def test_keeps_the_end(self) -> None:
        assert TokenTail(max_tokens=2).truncate("abcdefghijkl") == "efghijkl"

    def test_empty_text(self) -> None:
        assert TokenTail(max_tokens=5).truncate("") == ""

    @given(text=st.text(), max_tokens=st.integers(min_value=0, max_value=50))
    def test_result_is_a_bounded_suffix(self, text: str, max_tokens: int) -> None:
        result = TokenTail(max_tokens=max_tokens).truncate(text)
        assert text.endswith(result)
        assert len(result) <= max_tokens * TokenTail.CHARS_PER_TOKEN
        if len(text) <= max_tokens * TokenTail.CHARS_PER_TOKEN and max_tokens:
            assert result == text
