"""HotpotQA task loading and download."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import structlog
from datasets import load_dataset

logger = structlog.get_logger(__name__)

DEFAULT_DATA_DIR: Path = Path.home() / ".methodos" / "eval_data"


@dataclass(frozen=True, slots=True)
class HotpotQATask:
    """One HotpotQA multi-hop question."""

    question: str
    answer: str
    supporting_facts: tuple[str, ...]
    id: str

    def to_query(self) -> str:
        """Return the question text for the agent."""
        return self.question


@dataclass(frozen=True, slots=True, kw_only=True)
class HotpotQADataset:
    """Local JSONL cache of the HotpotQA distractor validation split.

    Attributes:
        directory: Directory holding the cached JSONL file.
        split: Dataset and split label recorded in run manifests.
    """

    directory: Path = DEFAULT_DATA_DIR
    split: str = "hotpot_qa/distractor/validation"

    FILENAME: ClassVar[str] = "hotpotqa_dev_distractor.jsonl"

    @property
    def path(self) -> Path:
        """Return the path of the cached JSONL file."""
        return self.directory / self.FILENAME

    def download_if_missing(self, *, limit: int = 500) -> Path:
        """Download the distractor split unless it is already cached.

        Args:
            limit: Maximum number of examples to write on first download.

        Returns:
            Path to the cached JSONL file.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        out_path = self.path
        if out_path.exists():
            return out_path

        logger.info("hotpotqa_download_started", path=str(out_path), limit=limit)
        ds = load_dataset("hotpot_qa", "distractor", split="validation", trust_remote_code=True)
        with out_path.open("w", encoding="utf-8") as f:
            for i, row in enumerate(ds):
                if i >= limit:
                    break
                record = {
                    "_id": row["id"],
                    "question": row["question"],
                    "answer": row["answer"],
                    "supporting_facts": [s[0] for s in row["supporting_facts"]],
                }
                f.write(json.dumps(record) + "\n")
        logger.info("hotpotqa_download_completed", path=str(out_path))
        return out_path

    @staticmethod
    def load_tasks(*, path: Path, limit: int | None = None) -> Iterator[HotpotQATask]:
        """Yield HotpotQA tasks from a JSONL file produced by `download_if_missing`.

        Args:
            path: JSONL file to read.
            limit: Maximum number of tasks to yield; `None` reads every task.

        Yields:
            One `HotpotQATask` per non-blank line.
        """
        count = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                yield HotpotQATask(
                    question=record["question"],
                    answer=record["answer"],
                    supporting_facts=tuple(record.get("supporting_facts", [])),
                    id=record["_id"],
                )
                count += 1
                if limit is not None and count >= limit:
                    break
