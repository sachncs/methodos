import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

/**
 * Optional reproduction results, read at build time from
 * ../eval/results/hotpotqa.json (override with METHODOS_RESULTS_FILE).
 *
 * Schema:
 * {
 *   "benchmark": "HotpotQA (distractor, dev)",
 *   "model": "gpt-4o-mini",
 *   "seeds": [0, 1, 2],
 *   "n": 200,
 *   "with_pg": { "em": 0.0, "f1": 0.0 },
 *   "without_pg": { "em": 0.0, "f1": 0.0 },
 *   "delta": { "em": 0.0, "em_ci95": [lo, hi], "f1"?: 0.0, "f1_ci95"?: [lo, hi] },
 *   "date"?: "YYYY-MM-DD", "commit"?: "sha", "notes"?: "..."
 * }
 * Scores are percentages (0–100).
 */
export interface Reproduction {
  benchmark: string;
  model: string;
  seeds: number[];
  n: number;
  with_pg: { em: number; f1: number };
  without_pg: { em: number; f1: number };
  delta: { em: number; em_ci95: [number, number]; f1?: number; f1_ci95?: [number, number] };
  date?: string;
  commit?: string;
  notes?: string;
}

const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const isPair = (v: unknown): v is [number, number] => Array.isArray(v) && v.length === 2 && v.every(isNum);

function validate(raw: unknown): Reproduction {
  const r = raw as Record<string, any>;
  const problems: string[] = [];
  if (typeof r?.benchmark !== "string") problems.push("benchmark");
  if (typeof r?.model !== "string") problems.push("model");
  if (!Array.isArray(r?.seeds) || !r.seeds.every(isNum)) problems.push("seeds");
  if (!isNum(r?.n)) problems.push("n");
  for (const arm of ["with_pg", "without_pg"]) {
    if (!isNum(r?.[arm]?.em) || !isNum(r?.[arm]?.f1)) problems.push(arm);
  }
  if (!isNum(r?.delta?.em) || !isPair(r?.delta?.em_ci95)) problems.push("delta");
  if (problems.length) throw new Error(`Invalid eval results file: bad ${problems.join(", ")}`);
  return r as Reproduction;
}

export function loadReproduction(): Reproduction | undefined {
  const file = process.env.METHODOS_RESULTS_FILE ?? resolve(process.cwd(), "../eval/results/hotpotqa.json");
  if (!existsSync(file)) return undefined;
  return validate(JSON.parse(readFileSync(file, "utf8")));
}

/** Results reported in the paper. Not reproduced by this package. */
export const PAPER = {
  citation: "Lu, Chen, Wu, Arık. Procedural Graphs: Self-Evolving Execution Structures for LLM Agents. arXiv:2609.09153, 2026.",
  url: "https://arxiv.org/abs/2609.09153",
  table: "Table 2",
  benchmark: "HotpotQA",
  arms: {
    guided: { label: "Scratch + evolution (paper)", em: 66.3, f1: 78.79 },
    baseline: { label: "Unguided baseline (paper)", em: 58.8, f1: 71.21 },
  },
};
