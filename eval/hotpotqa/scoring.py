"""HotpotQA answer scoring: per-task result rows, EM, token F1 and aggregates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class EvalResult:
    """One per-task result row.

    Attributes:
        task_id: HotpotQA example id.
        question: Question text.
        expected_answer: Gold answer.
        predicted_answer: Answer parsed from the solver output; empty when the
            solver never answered.
        with_pg: Whether procedural guidance was injected.
        em: Exact match score (0.0 or 1.0).
        f1: Token F1 score.
    """

    task_id: str
    question: str
    expected_answer: str
    predicted_answer: str
    with_pg: bool
    em: float
    f1: float

    def to_json_dict(self) -> dict[str, object]:
        """Return the row as a JSON-serializable dictionary."""
        return asdict(self)

    @classmethod
    def from_json_dict(cls, record: Mapping[str, object]) -> EvalResult:
        """Build a row from a dictionary written by `to_json_dict`.

        Args:
            record: Decoded JSON object.

        Returns:
            The result row.
        """
        return cls(
            task_id=str(record["task_id"]),
            question=str(record["question"]),
            expected_answer=str(record["expected_answer"]),
            predicted_answer=str(record["predicted_answer"]),
            with_pg=bool(record["with_pg"]),
            em=float(str(record["em"])),
            f1=float(str(record["f1"])),
        )


@dataclass(frozen=True, slots=True)
class EvalAggregates:
    """Aggregate EM and F1 across an evaluation set.

    Attributes:
        em: Mean exact match.
        f1: Mean token F1.
        n: Number of results aggregated.
    """

    em: float
    f1: float
    n: int


class AnswerScorer:
    """SQuAD-style answer scoring: normalization, exact match and token F1."""

    @staticmethod
    def normalize(text: str) -> str:
        """Lowercase, strip, collapse whitespace, return single-spaced string."""
        return " ".join(text.lower().strip().split())

    @classmethod
    def exact_match(cls, predicted: str, gold: str) -> float:
        """Return 1.0 if normalized strings match, else 0.0."""
        return 1.0 if cls.normalize(predicted) == cls.normalize(gold) else 0.0

    @classmethod
    def token_f1(cls, predicted: str, gold: str) -> float:
        """Compute token-level F1 between predicted and gold strings."""
        predicted_tokens = cls.normalize(predicted).split()
        gold_tokens = cls.normalize(gold).split()
        if not predicted_tokens or not gold_tokens:
            return 0.0
        common: dict[str, int] = {}
        for token in predicted_tokens:
            common[token] = common.get(token, 0) + 1
        overlap = 0
        for token in gold_tokens:
            if common.get(token, 0) > 0:
                overlap += 1
                common[token] -= 1
        if overlap == 0:
            return 0.0
        precision = overlap / len(predicted_tokens)
        recall = overlap / len(gold_tokens)
        return 2 * precision * recall / (precision + recall)

    @staticmethod
    def aggregate(results: Sequence[EvalResult]) -> EvalAggregates:
        """Aggregate EM and F1 across `results`.

        Returns:
            Zero-valued aggregates if `results` is empty.
        """
        if not results:
            return EvalAggregates(em=0.0, f1=0.0, n=0)
        return EvalAggregates(
            em=sum(r.em for r in results) / len(results),
            f1=sum(r.f1 for r in results) / len(results),
            n=len(results),
        )
