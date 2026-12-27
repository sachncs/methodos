# Evaluation

`methodos` ships one benchmark harness, HotpotQA, in `eval/hotpotqa/`. It
needs the `eval` extra. This page covers:

- what the paper reports;
- what this repository has measured so far;
- how to reproduce a run;
- what each run writes to disk.

## Status: one local small-model run, no paper-scale run yet

One real run has been done on this code (2026-12-27, commit `c1a5b4c`). It is
a harness and integration check, **not** a replication of the paper:

- **Model:** `ollama/qwen2.5:3b`, a 3B model served locally by Ollama, for
  both the solver and the guidance. The paper uses far larger models.
- **Retriever:** the live Wikipedia search API (the `WikipediaSearch` class
  under "Plugging in a real search backend" below), not the HotpotQA
  distractor paragraphs.
- **Graph:** `site/src/data/example-graph.json`, a hand-written 7-node
  multi-hop procedure at revision 0. It was never evolved on HotpotQA, so
  this is not the paper's "Scratch + Online Evolution" mode.
- **Tasks:** 100 tasks from `hotpot_qa/distractor/validation`
  (`task_ids_sha256` `e047cdbd…`), seeds 0–2, temperature 0, at most 4 solver
  steps, guidance from 2 hops.

| Metric | Baseline | Graph-guided | Delta | Paired bootstrap 95% CI |
|---|---|---|---|---|
| EM | 0.1633 | 0.1067 | -0.0567 | [-0.1233, +0.0100] |
| F1 | 0.2420 | 0.1609 | -0.0812 | [-0.1527, -0.0102] |

Per seed (EM / F1): baseline 0.17/0.256, 0.16/0.232, 0.16/0.238;
graph-guided 0.10/0.168, 0.10/0.149, 0.12/0.166.

With this graph the guidance **hurts** F1. Most of the gap is unanswered
questions: in seed 0, 29 guided answers were empty against 8 for the
baseline. The hand-written procedure (decompose, search, look up, refine,
verify, answer) needs more steps than the 4-step limit allows, so the solver
runs out of steps before it answers. The paper's gains come from graphs
evolved on the task, and this run did not evolve one.

This run also exposed a scoring bug, now fixed. Models added an explanation
after `Answer:`, which made correct answers score EM 0. The parser now keeps
only the first line after the marker.

No EM or F1 number on the product site comes from this code. A paper-scale
run with an evolved graph and a frontier model has not been done.

The pipeline itself is tested end to end:

- `tests/eval/test_pipeline.py` runs the full harness on a bundled six-task,
  HotpotQA-shaped fixture (`tests/eval/fixtures/`).
- That test uses a deterministic fake LLM and a graph stored in a temporary
  filesystem repository.
- It checks the manifests, the per-task results, the summaries and the
  multi-seed comparison.

The fixture scores in those tests are made up and do not measure anything.

## Paper-reported numbers

These come from the paper, not from this repository (arXiv 2609.09153v1,
Table 2, HotpotQA):

| Construction Mode (as labelled in the paper) | Ans EM | Ans F1 |
|---|---|---|
| Unguided Baseline (w/o PG) | 58.8 | 71.21 |
| Mode 5: Scratch + Online Evolution | 66.30 | 78.79 |

This harness is not a replication of the paper's setup. Its solver, prompts,
retrieval backend and models may all differ from the paper's. Do not expect
the two to match until a run with a real retriever and the paper's model has
been done and published here.

## Reproducing a run

### Prerequisites

```bash
uv sync --extra eval          # installs `datasets` for the HotpotQA download
export OPENAI_API_KEY=sk-...  # or the key for whichever provider --model uses
```

The solver and guidance calls go through litellm, so the key must match the
model you pass:

| `--model` | Environment variable |
|---|---|
| `gpt-4o-mini` (default), other OpenAI models | `OPENAI_API_KEY` |
| `anthropic/...` or `claude-...` | `ANTHROPIC_API_KEY` |
| `groq/...` | `GROQ_API_KEY` |

The graph-guided arm loads its graph from the storage backend set in the
environment: `PGRAPH_BACKEND` (`sqlite` by default, `filesystem` or
`postgres`), `PGRAPH_HOME` (defaults to `~/.methodos`) and, for Postgres,
`PGRAPH_POSTGRES_DSN`. Without `--graph-id`, or if the graph is missing, only
the baseline arm runs.

Each question runs as a short ReAct loop of up to four solver steps:

1. The solver prompt holds the guidance (graph-guided arm only), every
   earlier step as an `Action:`/`Observation:` pair, and the question.
2. A reply containing `Answer:` ends the loop. The predicted answer is the
   first non-empty line after the last case-insensitive `Answer:` marker, so
   colons in the reasoning before it, and any explanation after it, do not
   leak into the prediction.
3. Any other reply is a search. The query is the first non-empty line after
   the last `Search:` marker, or the whole reply when there is none. The harness
   awaits the search backend with that query and records the result as the
   step's observation.

The default search backend, `EchoSearch`, returns `(no results for: ...)` for
every query. Both arms then answer from the model's own knowledge. For a
meaningful comparison, plug in a real retriever first (see "Plugging in a
real search backend" below).

### Run three seeds, then compare

Run the commands from the repository root. Results go to `eval/results/`.

```bash
for seed in 0 1 2; do
  python -m eval.hotpotqa.run --graph-id my-graph --n 200 --seed "$seed" --model gpt-4o-mini
done
```

Each invocation prints the two run directories it wrote. One is the baseline
run and the other is the graph-guided run. Pass them to the comparison,
seed-matched:

```bash
python -m eval.hotpotqa.compare \
  --baseline  eval/results/<ts>-baseline-seed0-<id> eval/results/<ts>-baseline-seed1-<id> eval/results/<ts>-baseline-seed2-<id> \
  --treatment eval/results/<ts>-graph-guided-seed0-<id> eval/results/<ts>-graph-guided-seed1-<id> eval/results/<ts>-graph-guided-seed2-<id> \
  --output    eval/results/comparison-hotpotqa-gpt-4o-mini
```

`methodos eval --benchmark hotpotqa --graph-id my-graph --n 200 --seed 0`
runs the same thing as `python -m eval.hotpotqa.run`, writing to the default
`eval/results/`. It needs a source checkout, because the `eval` package is
not shipped in the wheel.

### Run options

| Flag | Default | Effect |
|---|---|---|
| `--n` | 200 | Number of tasks: the first `n` of the cached split, shuffled by `--seed`. |
| `--seed` | 0 | Task order. Every seed evaluates the same task ids. |
| `--model` | `gpt-4o-mini` | litellm model used for both the solver and the guidance. |
| `--graph-id` | none | Graph for the guided arm. Omit it to run the baseline only. |
| `--results-dir` | `eval/results` | Root for run directories. |

Comparison options: `--resamples` (default 10 000) and `--bootstrap-seed`
(default 0).

### Cost knobs

- **LLM calls per task:** the baseline makes up to 4 solver calls. The guided
  arm makes up to 4 solver calls plus up to 4 guidance calls. The guidance
  cache key includes the trajectory window, which grows every step, so
  within one question each step usually makes its own guidance call.
- **Search calls per task:** each arm calls the search backend up to 4
  times, once for every step that does not answer.
- **Total calls:** at most `n x seeds x (4 + 8)` with a graph, or
  `n x seeds x 4` for the baseline only.
- **What to turn down:** `--n` and the number of seeds are the main knobs.
  Try `--n 5` first to check the wiring.
- **Decoding:** every call uses temperature 0.
- **No response cache:** the harness has none, so every rerun pays again.
- **Download:** the first run downloads 500 examples of the distractor
  validation split to `~/.methodos/eval_data/hotpotqa_dev_distractor.jsonl`.
  Later runs reuse that file.
- **What seeds measure:** seeds change only the task order. At temperature 0,
  differences between seeds mostly reflect provider-side nondeterminism.

## Outputs

### Run directory: `eval/results/<run_id>/`

`run_id` has the form `<UTC timestamp>-<mode>-seed<seed>-<8 hex>`, for example
`20270105T101500Z-graph-guided-seed0-1a2b3c4d`.

| File | Contents |
|---|---|
| `manifest.json` | Run identity and reproduction settings (below). |
| `results.jsonl` | One row per task: `task_id`, `question`, `expected_answer`, `predicted_answer`, `with_pg`, `em`, `f1`. |
| `summary.json` | `run_id`, `mode`, `seed`, `n`, mean `em`, mean `f1`. |

`manifest.json` fields:

| Field | Meaning |
|---|---|
| `run_id`, `created_at` | Run id and UTC ISO 8601 timestamp. |
| `mode` | `baseline` or `graph-guided`. |
| `model`, `seed`, `n` | As passed on the command line; `n` is the number of tasks actually evaluated. |
| `dataset_split` | `hotpot_qa/distractor/validation`. |
| `task_ids_sha256` | SHA-256 of the sorted, newline-joined task ids. Equal digests mean equal task sets. |
| `git_commit`, `git_dirty` | `git rev-parse HEAD` and whether `git status --porcelain` was non-empty. Outside a checkout they are `unknown` and `null`. |
| `package_version`, `python_version` | Installed `methodos` version and interpreter version. |
| `guidance` | `graph_id`, `graph_revision`, `guidance_hops`, `trajectory_window`, `solver_max_steps`, `temperature`. |
| `evolution` | For graph-guided runs, the graph's `graph_revision` and `graph_metadata`. `null` for baseline runs. The harness never evolves the graph during a run. |

### Comparison: `comparison.json` and `comparison.md`

`PairedComparison` (`eval/hotpotqa/compare.py`) checks its inputs before
computing anything:

- it pairs baseline and treatment runs by seed;
- it requires every run to cover the same task ids;
- it raises an error on duplicate or unmatched seeds.

For each metric (EM and F1) it reports:

- **Per-seed means** for both arms.
- **Pooled means:** each arm's mean, averaged over seeds.
- **Delta:** treatment minus baseline. It is computed per task, averaged over
  seeds, then averaged over tasks, so every seed has equal weight.
- **95% paired bootstrap CI** of the delta. Each resample draws task ids with
  replacement and averages the per-task deltas. Drawing a task brings its
  scores in both arms and in every seed, so the pairing is preserved. The
  bounds are the 2.5th and 97.5th percentiles (linear interpolation). The
  bootstrap RNG uses a fixed seed (`--bootstrap-seed`), so reruns give the
  same interval.

`comparison.json` holds the full report. `comparison.md` holds the same data
as two Markdown tables: pooled deltas with CIs, and per-seed means with run
ids.

## Plugging in a real search backend

Any async callable that takes a query string and returns an observation
string works. The harness calls it once for every solver step that does not
answer, and shows the returned string to the solver as that step's
observation:

<!-- doc-test: skip downloads HotpotQA and calls a real LLM -->
```python
import asyncio

from eval.hotpotqa.run import HotpotQAEvaluation


import httpx


class WikipediaSearch:
    """Top-3 Wikipedia hits plus the lead extract of the best one."""

    ENDPOINT = "https://en.wikipedia.org/w/api.php"

    def __init__(self) -> None:
        self.client = httpx.AsyncClient(
            headers={"User-Agent": "methodos-eval/0.2 (benchmark harness)"}, timeout=20.0
        )

    async def __call__(self, query: str) -> str:
        found = await self.client.get(
            self.ENDPOINT,
            params={"action": "query", "list": "search", "srsearch": query,
                    "srlimit": 3, "format": "json"},
        )
        hits = found.json()["query"]["search"]
        if not hits:
            return f"(no results for: {query})"
        page = await self.client.get(
            self.ENDPOINT,
            params={"action": "query", "prop": "extracts", "exintro": 1,
                    "explaintext": 1, "titles": hits[0]["title"], "format": "json"},
        )
        extract = next(iter(page.json()["query"]["pages"].values())).get("extract", "")
        titles = ", ".join(hit["title"] for hit in hits)
        return f"Top results: {titles}\n{hits[0]['title']}: {extract[:1200]}"


asyncio.run(
    HotpotQAEvaluation(
        graph_id="my-graph", n=100, seed=0, model="ollama/qwen2.5:3b",
        search=WikipediaSearch(),
    ).execute()
)
```

`HotpotQAEvaluation` also accepts `llm=` (any `LLMClient`), `dataset=`
(a `HotpotQADataset`) and `results_dir=`. The fixture test uses these to run
offline.

## Wiring other paper benchmarks

The paper also evaluates on MultiChallenge, GDPval, ALFWorld, τ-bench, BFCL
and EnterpriseArena. Each needs a heavy domain-specific environment, so
`methodos` does not bundle them. To wire one up:

1. Write the task loader and scorer in `eval/<name>/`.
2. Write a solver that satisfies the `Solver` protocol
   (`async def step(state) -> str`).
3. Wrap it in `PGAdapter`, which injects guidance into `state.context`.
4. Reuse `RunManifest`, `RunDirectory` and `PairedComparison` for the
   manifests and the paired statistics.

## CI

CI does not run the benchmark, because it needs network access and LLM
credentials. CI does run the harness tests (`tests/test_eval_hotpotqa.py` and
`tests/eval/`), which work offline.
