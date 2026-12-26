"""Token-budgeted text truncation (the paper's `Tail_{L_max}`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

__all__ = ["TokenTail"]


@dataclass(frozen=True, slots=True)
class TokenTail:
    """Keeps the last `max_tokens` tokens of a text.

    The refiner prompt in Algorithm 1 (§3.3) sees `Tail_{L_max}` of the
    concatenated diagnostic traces: the end of the text is kept because the
    most recent steps carry the failure. Tokens are approximated as four
    characters, which needs no tokenizer and is stable across providers.

    Attributes:
        max_tokens: Token budget; zero yields an empty string.
    """

    max_tokens: int

    CHARS_PER_TOKEN: ClassVar[int] = 4

    def __post_init__(self) -> None:
        """Reject negative budgets.

        Raises:
            ValueError: If `max_tokens` is negative.
        """
        if self.max_tokens < 0:
            raise ValueError(f"max_tokens must be non-negative, got {self.max_tokens}")

    @property
    def char_budget(self) -> int:
        """Return the character budget equivalent to `max_tokens`."""
        return self.max_tokens * self.CHARS_PER_TOKEN

    def truncate(self, text: str) -> str:
        """Return `text` cut from the beginning so that its end fits the budget."""
        if self.max_tokens == 0:
            return ""
        return text if len(text) <= self.char_budget else text[-self.char_budget :]
