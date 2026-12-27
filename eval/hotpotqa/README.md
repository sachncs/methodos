# HotpotQA Eval Harness

This harness runs paired baseline vs graph-guided evaluations on HotpotQA
multi-hop questions. Every run writes a manifest, per-task results and a
summary. A separate command compares runs across seeds with paired bootstrap
CIs.

No results are published yet. The harness was built and tested without an
LLM API key. See `docs/evaluation.md` for the paper-reported numbers, exact
reproduction steps and the output formats.

## Run

```bash
uv sync --extra eval
export OPENAI_API_KEY=sk-...
for seed in 0 1 2; do
  python -m eval.hotpotqa.run --graph-id my-graph --n 200 --seed "$seed" --model gpt-4o-mini
done
python -m eval.hotpotqa.compare \
  --baseline  eval/results/<baseline run dirs, one per seed> \
  --treatment eval/results/<graph-guided run dirs, one per seed> \
  --output    eval/results/comparison-<name>
```

`methodos eval --benchmark hotpotqa ...` is the Typer equivalent of
`python -m eval.hotpotqa.run`.

## Files

- `tasks.py`: `HotpotQATask` and `HotpotQADataset`, which handles the
  download, caching and loading of the split.
- `solver.py`: `HotpotQASolver`, a ReAct-style solver whose prompt shows
  earlier actions and observations, `ReactReply`, which splits a reply into
  an answer or a search query, and `EchoSearch`, a placeholder search
  backend that finds nothing.
- `scoring.py`: `EvalResult` and `AnswerScorer`, which computes EM, token F1
  and aggregates.
- `records.py`: `RunManifest`, `GitRevision`, `RunDirectory` and `RunRecord`,
  which write and read `eval/results/<run_id>/`.
- `run.py`: `HotpotQAEvaluation`, the runner and the `python -m` entry point.
- `compare.py`: `PairedComparison` and `CompareCommand`, which produce
  `comparison.json` and `comparison.md`.
