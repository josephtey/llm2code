# Pipeline Architecture Plan

## Goal
A clean, handoff-ready system for inferring hidden functions via active test-case querying.
An inference agent (Claude) iteratively queries an oracle for input→output pairs, proposes
candidate implementations, and stops when confident. Supports both Python ground-truth oracles
and LLM-backed oracles (where the "function" is a prompt given to another model).

---

## File Structure

```
pipeline/
├── PLAN.md               (this file)
├── README.md             (usage guide + architecture overview)
├── report.md             (summary of experimental results)
│
├── oracle.py             (Oracle base class + GroundTruthOracle + LLMOracle)
├── cache.py              (Persistent cache for oracle query results)
├── inference.py          (Inference agent loop)
├── evaluator.py          (Eval case generation + candidate scoring)
├── program.py            (ProgramSpec dataclass + built-in program definitions)
├── run.py                (CLI entry point)
│
└── results/              (auto-created; per-run output)
    ├── cache/            (oracle caches, one JSON file per oracle)
    ├── inference/        (inference logs, one JSON per program)
    ├── eval_cases/       (eval test cases, one JSON per program)
    └── scores.json       (final scores for all evaluated programs)
```

---

## Module Design

### `cache.py` — `OracleCache`
- Persistent JSON cache: `{serialized_inputs -> output}`
- One cache file per oracle (keyed by oracle id)
- Async-safe (asyncio.Lock for concurrent writes)
- `get(inputs: list) -> output | None`
- `set(inputs: list, value: any) -> None`
- Inputs serialized as JSON string for stable key

### `oracle.py` — Oracle abstraction
Base class `Oracle`:
- `id: str` — unique identifier for this oracle (used as cache filename)
- `async def query(inputs: list) -> any` — single query
- `async def query_batch(inputs_list: list[list], sem: asyncio.Semaphore) -> list[dict]`
- All queries go through the cache automatically

`GroundTruthOracle(Oracle)`:
- Constructed from: `name`, `source_code: str` (Python `def solution(...)`)
- Executes source code in subprocess (2s timeout, multiprocessing.Process)
- Config: `timeout_seconds=2`

`LLMOracle(Oracle)`:
- Constructed from: `name`, `model: str`, `prompt_template: str`
  - `prompt_template` uses `{inputs}` placeholder, e.g.:
    `"Count the characters in this string: '{inputs[0]}'. Reply with only the integer."`
- Config: `model` (default `"gpt-4o"`), `response_parser` (default: `int(response)`)
- `response_parser: Callable[[str], any]` — converts raw LLM text to Python value

### `program.py` — `ProgramSpec`
Dataclass holding everything needed to run inference on one program:
```python
@dataclass
class ProgramSpec:
    name: str
    signature: str           # e.g. "solution(a: int, b: int) -> int"
    params: list[tuple]      # e.g. [("a", "int"), ("b", "int")]
    oracle: Oracle           # GroundTruthOracle or LLMOracle
    level: int | str         # difficulty level or "llm"
    description: str = ""
```
Built-in specs for all 20 programs (levels 1–4) + the GPT-5 char-count example.

### `inference.py` — `InferenceConfig` + `run_inference`
`InferenceConfig` (dataclass, all configurable):
```python
@dataclass
class InferenceConfig:
    agent_model: str = "claude-sonnet-4-6"        # inference agent model
    max_rounds: int = 10
    max_queries_per_round: int = 50
    temperature: float = 0.3
    stop_on_consecutive_passing: int = 2           # rounds candidate must pass all seen examples
    anthropic_api_key: str = field(default_factory=lambda: os.environ["ANTHROPIC_API_KEY"])
```
Fixed (not configurable):
- Prompt structure (failure feedback, submit semantics)
- Parsing logic (delimiter-based format)
- Output schema

`run_inference(spec: ProgramSpec, config: InferenceConfig, force=False) -> InferenceResult`
- Returns `InferenceResult(final_candidate, rounds_used, total_queries, stop_reason, rounds_log)`
- Saves to `results/inference/{spec.name}_inference.json`

### `evaluator.py` — `EvalConfig` + `generate_eval_cases` + `score_candidate`
`EvalConfig` (dataclass, all configurable):
```python
@dataclass
class EvalConfig:
    n_eval_cases: int = 100
    diversity_model: str = "gpt-4o"               # model for generating diverse inputs
    openai_api_key: str = field(default_factory=lambda: os.environ["OPENAI_API_KEY"])
```

`generate_eval_cases(spec: ProgramSpec, config: EvalConfig, force=False) -> list[dict]`
- For `GroundTruthOracle`: asks Claude to generate edge-case inputs targeting the source code,
  then executes ground truth to get outputs
- For `LLMOracle`: asks the diversity model to generate diverse inputs (no source code visible),
  then queries the oracle for outputs (cache hit for already-seen inputs)
- Saves to `results/eval_cases/{spec.name}_eval.json`

`score_candidate(candidate_code: str, test_cases: list[dict]) -> ScoreResult`
- Runs candidate in subprocess against all test cases
- Returns `ScoreResult(pass_rate, passed, total)`

### `run.py` — CLI
```
python run.py --program fizzbuzz_single
python run.py --program fizzbuzz_single --level 4
python run.py --all
python run.py --program count_characters_gpt5 --max-queries 50
python run.py --list                    # show all available programs
```
Flags:
- `--program NAME` — run one program
- `--level N` — run all programs at level N
- `--all` — run all programs
- `--max-rounds N` — override InferenceConfig.max_rounds
- `--max-queries N` — override InferenceConfig.max_queries_per_round
- `--agent MODEL` — override inference agent model
- `--force` — re-run even if cached results exist
- `--skip-eval-gen` — skip generating new eval cases
- `--list` — list all programs and exit

---

## What Is Fixed vs. Configurable

### Fixed (hard-coded, not exposed):
- Prompt structure and wording (failure feedback, submit semantics, format instructions)
- Delimiter-based response format (SUBMIT / QUERIES / CANDIDATE / END blocks)
- Cache storage format (JSON, one file per oracle)
- Output directory structure (`results/`)
- Subprocess execution with 2s timeout for code running

### Configurable (via dataclass fields or CLI flags):
- Inference agent model, temperature, max rounds, max queries per round
- Early stopping threshold (consecutive passing rounds)
- Eval diversity model, number of eval cases
- Whether to force re-run or use cached results
- Oracle model and prompt template (for LLMOracle)

---

## Key Design Principles
1. **Oracle is the only external dependency during inference** — swap out ground truth vs. LLM by changing the oracle
2. **Cache is always on** — no option to disable, ensures reproducibility
3. **Configs are dataclasses** — can be constructed programmatically or via CLI
4. **Results are always saved** — every run writes JSON logs; re-runs are idempotent with `force=False`
5. **No implicit globals** — all state flows through explicit arguments

---

## Relationship to Experiment Results
The pipeline codifies the final working system from `experiments/program_inference_0308/`.
Key learnings incorporated:
- Failure feedback in prompts (fixes grade_calculator, triangle_type)
- `submit` semantics (game ends on submit; enforces confidence)
- 50 queries/round needed for hard programs
- Delimiter-based response format (avoids JSON escaping issues with Python expressions)
- Cache for LLM oracle stability
