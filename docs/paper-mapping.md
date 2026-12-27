# Paper Mapping

methodos implements *Procedural Graphs: Self-Evolving Execution Structures for
LLM Agents* (Lu, Chen, Wu, Arik; Google; arXiv
[2609.09153](https://arxiv.org/abs/2609.09153), September 2026). This page maps
each equation, Algorithm 1 line and setting of the paper to the class or method
that implements it, then lists every place where methodos deliberately differs.

References use `path::Class.method`. Every one names a symbol that exists in
the current tree.

## Equations

| Paper | Subject | Implementation |
|---|---|---|
| Eq. 1, §3.1 | `G = (V, R, E, Φ)`, `E ⊆ V × R × V` | `methodos/domain/schema.py::ProceduralGraph` (`nodes` = V, `edges` = E), `Relation` (R), `Edge`, `Attribute` (Φ: condition, guidance, pitfalls) |
| Eq. 2, §3.2 | `u_t = Match(a_{t-1}, V)` | `methodos/domain/locality.py::ActionMatcher.match` (exact match) |
| Eq. 2, §3.2 | `G_t = N_h(u_t)`, or `G` when matching fails | `methodos/adapter.py::PGAdapter.locate`, which calls `methodos/domain/locality.py::NeighborhoodExtractor.extract` |
| Eq. 2, §3.2 | `g_t = Ψ(G_t, q, T_{t-w:t})` | `methodos/guidance.py::GuidanceGenerator.generate`, prompt built by `methodos/guidance.py::GuidancePrompt.user_prompt` |
| Eq. 2, §3.2 | `a_0 = Start` | `methodos/adapter.py::PGAdapter.last_action` returns `Start` before the first step |
| Eq. 3, §3.2 | `a_t ~ P_solver(· | q, T_t, g_t)` | `methodos/adapter.py::PGAdapter.step`, which calls `Solver.step` with `AgentState` (guidance in `AgentState.context`) |
| Eq. 4, §3.3 | `S_val(G)` = mean task score on `D_val` | `methodos/evolution/rollout.py::RolloutBatch.mean_score` over `methodos/evolution/engine.py::EvolutionEngine.evaluate` |
| Eq. 5, §3.3 | Accept iff `S_val(G_cand) ≥ S_val(G_{k-1})` | `methodos/evolution/gate.py::MeanScoreGate.accepts` (the default gate) |
| Eq. 6, §3.3 | `ΔG_{k+1} ~ P_refiner(· | G_k, C_{k+1}, H_rejected)` | `methodos/evolution/refiner.py::Refiner.propose`, prompt built by `Refiner.user_prompt` |
| §3.3 step 1 | Task score `S_i ∈ [0, 1]` | `methodos/evolution/rollout.py::TaskScorer` (default `BinaryScorer`), range enforced by `RolloutResult` |
| §3.3 step 4 | `Tail_{L_max}` keeps the last `L_max` tokens | `methodos/evolution/refiner.py::TraceTail.render`, which uses `methodos/domain/text.py::TokenTail.truncate` |

## Algorithm 1 (App. B.6)

| Line | Pseudocode | Implementation |
|---|---|---|
| 1 | `S_0 ← Evaluate(G_0, D_val)` | `methodos/evolution/engine.py::EvolutionEngine.run` evaluates the starting graph once |
| 2 | `H_rejected ← []` | `methodos/evolution/memory.py::RejectionMemory` created in `EvolutionEngine.__init__` |
| 3 | `for k = 1..K` | `EvolutionEngine.run`, `k_rounds` = K |
| 4 | `G_k ← G_{k-1}; S_k ← S_{k-1}` | `methodos/evolution/engine.py::EvolutionEngine.run_round` returns the incoming `EvolutionState` unless the candidate is accepted |
| 5 | Select training batch `B_k ⊂ D_train` | `methodos/evolution/engine.py::TrainingStrides.batch` (sequential strides with wraparound, App. B.1) |
| 6 | `E_k ← Rollout(G_{k-1}, B_k)` | `methodos/evolution/engine.py::EvolutionEngine.collect_diagnostic_traces`, which calls `methodos/evolution/rollout.py::RolloutRunner.run_all` |
| 7 | `C_k ← Tail_{L_max}(ConcatTrajectories(E_k))` | `methodos/evolution/refiner.py::TraceTail.render` with `Refiner.context_tokens` = `L_max` |
| 8 | `R_k ← SerializeRejections(H_rejected)` | `methodos/evolution/memory.py::RejectionMemory.snapshot` and `Rejection.render` |
| 9 | `ΔG_k ← Refiner(G_{k-1}, C_k, {S_i}, R_k)` | `methodos/evolution/refiner.py::Refiner.propose`; per-task scores appear in each trace header; the reply is parsed by `RefinerResponseParser.parse` |
| 10 | `(G_cand, d_k) ← PrepareCandidate(G_{k-1}, ΔG_k, c)` | `methodos/evolution/gate.py::StructuralCheck.prepare` returns `PreparedCandidate` (`graph`, `diagnostics`); edits are applied by `methodos/domain/edits.py::GraphEditor.apply` |
| 11–13 | On `d_k ≠ ∅`, append `(ΔG_k, G_cand, E_k, d_k)` and skip validation | `EvolutionEngine.run_round` adds a `Rejection` with `diagnostics` and records `RoundOutcome.REJECTED_STRUCTURAL` |
| 15 | `S_cand ← Evaluate(G_cand, D_val)` | `methodos/evolution/engine.py::EvolutionEngine.evaluate` |
| 16–17 | If `S_cand ≥ S_{k-1}`, accept (ties included) | `AcceptanceGate.accepts`, by default `methodos/evolution/gate.py::MeanScoreGate.accepts`; `RoundOutcome.ACCEPTED` |
| 19 | Else append `(ΔG_k, G_cand, E_k, S_cand)` | `EvolutionEngine.run_round` adds a `Rejection` with `val_score` and records `RoundOutcome.REJECTED_SCORE` |
| 22 | `return G_K` | `methodos/evolution/engine.py::EvolutionEngine.persist` saves the retained graph with a revision check and returns it |

### PrepareCandidate details (App. B.6)

| Paper | Implementation |
|---|---|
| Delete edges and nodes before adding nodes and edges | `methodos/domain/edits.py::GraphEditor.ordered` (phases: `EditDeleteEdge`, `EditDeleteNode`, `EditAddNode`, `EditAddEdge`, then `EditUpdateAttr`) |
| A `delete_edges` entry removes all edges between the endpoints, whatever the relation (App. B.5) | `methodos/domain/edits.py::EditDeleteEdge.apply` |
| Malformed edits and missing endpoints are failures | `GraphEdit.apply` raises `ValueError`; `StructuralCheck.prepare` turns it into an `edit_failed` diagnostic |
| Without cycles allowed, remove cycle-closing edges before validation | `methodos/domain/analysis.py::GraphAnalyzer.repair_cycles` (back edges of `GraphAnalyzer.cycle_closing_pairs`) called by `StructuralCheck.prepare` |
| With cycles allowed, skip repair and the acyclicity check | `StructuralCheck.allow_cycles`, `GraphAnalyzer.validate(allow_cycles=True)` |
| Every node needs a directed path to a terminal | `methodos/domain/analysis.py::GraphAnalyzer.validate` (`unreachable_from_terminal`) |
| Null condition for an unconditional transition (App. B.5, rule 2) | `methodos/domain/schema.py::Attribute.condition` is `str | None` |

## Settings

| Paper | Value | Implementation |
|---|---|---|
| §4 neighbourhood radius `h` | 2 | `PGAdapter(guidance_hops=2)`, `NeighborhoodExtractor.hops` |
| §4 trajectory window `w` | 3 | `PGAdapter(trajectory_window=3)`, `GuidanceGenerator.window`, `GuidancePrompt.window` |
| §4 greedy decoding | temperature 0 | `GuidanceGenerator.generate` and `Refiner.propose` call the LLM with `temperature=0.0` |
| App. B.1 stride `S` | 100 (HotpotQA), 20 (MultiChallenge) | `EvolutionEngine(train_batch_size=...)` → `TrainingStrides.stride` |
| §3.3 `L_max` | not stated | `methodos/evolution/refiner.py::Refiner.DEFAULT_L_MAX_TOKENS` = 8000, shared by `EvolutionEngine(l_max_tokens=...)` |
| Algorithm 1 cycle policy `c` | per task | `EvolutionEngine(allow_cycles=...)` → `StructuralCheck.allow_cycles` |

## Notation

| Paper symbol | Python name |
|---|---|
| `G`, `V`, `E` | `ProceduralGraph`, `ProceduralGraph.nodes`, `ProceduralGraph.edges` |
| `R` | `Relation` |
| `Φ(e)` | `Edge.attribute` (`Attribute`) |
| `q`, `T_t` | `AgentState.query`, `AgentState.trajectory` |
| `g_t` | return value of `GuidanceGenerator.generate`, placed in `AgentState.context` |
| `Ψ` | `LLMClient.complete` called by `GuidanceGenerator.generate` |
| `h`, `w` | `guidance_hops`, `trajectory_window` |
| `K`, `L_max`, `c` | `k_rounds`, `l_max_tokens`, `allow_cycles` |
| `B_k`, `S` | `TrainingStrides.batch(k)`, `train_batch_size` |
| `E_k` | `RolloutBatch` from `RolloutRunner.run_all` |
| `S_i` | `RolloutResult.score` (`Trajectory.score`) |
| `S_k` | `EvolutionState.validation.mean_score` |
| `d_k` | `PreparedCandidate.diagnostics` |
| `H_rejected` | `RejectionMemory` of `Rejection` entries |

## Paper-reported results

The paper's HotpotQA construction-strategy table (§5.3, Table 2) reports
Mode 5 (scratch graph with online evolution) at 66.30 Ans EM and 78.79 Ans F1,
against 58.8 EM and 71.21 F1 for the unguided baseline. These are the paper's
numbers, not methodos measurements; `eval/hotpotqa/` is the harness for
reproducing them.

## Divergences from the paper

| Aspect | Paper | methodos | Why |
|---|---|---|---|
| Attribute updates | Delete the edge and re-add it with new attributes | Also offers `EditUpdateAttr` (`update_attr`), applied after all additions | One edit instead of two for the common case; equivalent to delete + add. Persisted edits are unaffected, so no migration exists |
| Relation vocabulary | `LEADS_TO`, `TRIGGERS`, `PROVIDES_INPUT_FOR`, `CONVERGES_TO` (App. B.4) | `Relation.LEADS_TO`, `Relation.REQUIRES`, `Relation.REPLACES` | Stable wire format kept from earlier releases; only `LEADS_TO` is shared |
| Refiner reply format | One object with `add_nodes`, `delete_nodes`, `add_edges`, `delete_edges` arrays | One JSON array of `kind`-tagged edits (`Edit` union) | Pydantic discriminated union; batch order is restored by `GraphEditor.ordered` |
| Invalid refiner items | Malformed edits fail the candidate | `RefinerResponseParser.parse` drops items that do not validate and keeps the rest | A single malformed item should not discard an otherwise valid proposal |
| Terminals | Nodes with zero out-degree | `ProceduralGraph.terminal_ids` when declared; zero out-degree (`GraphAnalyzer.infer_terminals`) only when none is declared | Lets authors mark explicit end states |
| Self-loops | Not discussed | Rejected by the `Edge` validator | A self-loop gives ambiguous guidance |
| Doom loops | Not discussed | `RolloutRunner.run` aborts a rollout when the solver repeats its previous action | Stops runaway rollouts early |
| Acceptance gate | `S_cand ≥ S_prev` (Eq. 5) | Same rule by default (`MeanScoreGate`); `PairedBootstrapGate` is opt-in through `EvolutionEngine(gate=...)` | The `≥` rule accepts about half of no-op candidates (`scripts/gate_simulation.py`: 0.60 over 200 rounds of n=50, p=0.6); the paired bootstrap gate accepts 0.02 |
| Training batches | Sequential strides of `S` samples | Same with `train_batch_size`; the default `None` uses the whole training split every round | Small task sets need no stride |
| Rejection memory | Unbounded list of `(ΔG, G_cand, E_k, d_k or S_cand)` | Bounded FIFO (`rejection_memory_size`, default 32) of `Rejection(edits, val_score, diagnostics)`; the refiner sees edits plus score or diagnostics, not candidate graphs or traces | Keeps the refiner prompt bounded; the candidate is reproducible from the incumbent and the edits |
| Cycle repair choice | Unspecified which edge to drop | All edges of each DFS back edge, visiting nodes in insertion order and edges in list order; logged as `graph_cycle_repaired` | Deterministic and auditable |
| `L_max` | Unstated | 8000 tokens, approximated as 4 characters per token (`TokenTail.CHARS_PER_TOKEN`) | No tokenizer dependency |
| Task scores | `S_i ∈ [0, 1]` | Binary by default (`BinaryScorer`); fractional through a `TaskScorer`; out-of-range scores raise `ValueError` | The environment protocol only signals success or failure |
| Guidance caching | Not discussed | `GuidanceCache` keyed by `GuidanceKey` (graph id and revision, guidance hops, query, last action, trajectory window) | Repeated identical prompts reuse the guidance |
| Persistence and serving | Out of scope | SQLite, filesystem and Postgres stores, a CLI and a FastAPI service | Production deployment |
| Benchmarks | Seven benchmarks | HotpotQA harness only (`eval/hotpotqa/`) | Other benchmarks need their own simulators |
