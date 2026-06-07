# Pipeline: Program Inference via Active I/O Querying

A clean, self-contained system for inferring hidden Python functions via iterative input/output probing. Supports both Python ground-truth oracles and LLM-backed oracles, with persistent caching and configurable settings.

---

## Quick Start

```bash
# Activate the conda environment
conda activate lm2code

# List all available programs
python run.py --list

# Run inference on one program (generates eval cases + runs inference + scores)
python run.py --program fizzbuzz_single

# Run all level-4 programs
python run.py --level 4

# Run all 20 ground-truth programs
python run.py --all

# Re-run even if cached results exist
python run.py --program fizzbuzz_single --force

# Test LLM oracle path (requires OPENAI_API_KEY)
python run.py --program count_characters_gpt5
```

Required environment variables:
- `ANTHROPIC_API_KEY` — for the inference agent and eval case generator
- `OPENAI_API_KEY` — only needed for LLM oracle programs (e.g. `count_characters_gpt5`)

---

## Architecture

### Oracle types

**`GroundTruthOracle`** — executes a Python `solution()` function in a subprocess (2s timeout). Used for all 20 built-in programs (levels 1–4).

**`LLMOracle`** — queries an LLM with a prompt template and parses the response. Used for programs where the "hidden function" is actually a prompt given to another model (e.g. GPT-5 character counter).

### Cache

Every oracle query is cached to `results/cache/{oracle_id}.json`. Repeated queries for the same input always return the same output, ensuring reproducibility. The cache is persistent across runs.

### Inference loop

Each round:
1. Build a prompt with: signature, all accumulated I/O pairs, previous candidate + failures
2. Call Claude (inference agent) to get: new queries, candidate code, submit flag
3. Run queries against oracle to get new I/O pairs
4. Check if candidate passes all accumulated examples

Early stopping: `submit=True` OR `N` consecutive rounds where candidate passes all accumulated examples (default N=2).

### Evaluator

- `generate_eval_cases`: For ground-truth oracles, Claude suggests 100 diverse edge-case inputs, then the ground truth function is executed for outputs. For LLM oracles, Claude suggests inputs and the oracle provides outputs.
- `score_candidate`: Runs candidate code against test cases in a multiprocessing pool.

### Results directory

```
results/
├── cache/              # Oracle caches (one JSON per oracle)
├── inference/          # Inference logs (one JSON per program)
├── eval_cases/         # Eval test cases (one JSON per program)
└── scores.json         # Final scores for all evaluated programs
```

---

## Adding a New Program

### Ground-truth oracle

```python
from oracle import GroundTruthOracle
from program import ProgramSpec

MY_PROGRAM = ProgramSpec(
    name="my_program",
    signature="solution(x: int) -> int",
    params=[("x", "int")],
    oracle=GroundTruthOracle(
        id="my_program",
        source_code="""
def solution(x: int) -> int:
    return x * x
""",
    ),
    level=1,
    description="Square a number",
)
```

### LLM oracle

```python
from oracle import LLMOracle
from program import ProgramSpec

MY_LLM_PROGRAM = ProgramSpec(
    name="my_llm_program",
    signature="solution(s: str) -> int",
    params=[("s", "str")],
    oracle=LLMOracle(
        id="my_llm_program",
        model="gpt-4o",
        prompt_template="How many words are in this sentence: '{inputs[0]}'? Reply with only the integer.",
        response_parser=lambda r: int(r.strip()),
    ),
    level="llm",
    description="GPT-4o word counter",
)
```

Then run:
```python
import asyncio
from inference import InferenceConfig, run_inference
from evaluator import EvalConfig, generate_eval_cases, score_candidate

async def main():
    spec = MY_PROGRAM
    test_cases = await generate_eval_cases(spec, EvalConfig())
    result = await run_inference(spec, InferenceConfig())
    score = score_candidate(result.final_candidate, test_cases)
    print(f"Pass rate: {score.pass_rate:.1%}")

asyncio.run(main())
```

---

## Configuration Reference

### `InferenceConfig`

| Field | Default | Description |
|-------|---------|-------------|
| `agent_model` | `"claude-sonnet-4-6"` | Inference agent model |
| `max_rounds` | `10` | Maximum inference rounds |
| `max_queries_per_round` | `50` | Max queries the agent can make per round |
| `temperature` | `0.3` | Agent temperature |
| `stop_on_consecutive_passing` | `2` | Rounds candidate must pass all seen examples before auto-stopping |
| `anthropic_api_key` | `$ANTHROPIC_API_KEY` | Anthropic API key |

### `EvalConfig`

| Field | Default | Description |
|-------|---------|-------------|
| `n_eval_cases` | `100` | Number of eval test cases to generate |
| `diversity_model` | `"claude-sonnet-4-6"` | Model for generating diverse inputs |
| `anthropic_api_key` | `$ANTHROPIC_API_KEY` | Anthropic API key |

### CLI flags

| Flag | Description |
|------|-------------|
| `--program NAME` | Run one program |
| `--level N` | Run all programs at level N (1–4) |
| `--all` | Run all 20 ground-truth programs |
| `--list` | List all available programs and exit |
| `--max-rounds N` | Override `InferenceConfig.max_rounds` |
| `--max-queries N` | Override `InferenceConfig.max_queries_per_round` |
| `--agent MODEL` | Override inference agent model |
| `--force` | Re-run even if cached results exist |
| `--skip-eval-gen` | Skip generating new eval cases |

---

## Experimental Results

See `report.md` for the full results from `experiments/program_inference_0308`. Summary: **16/20 programs inferred at ≥97% pass rate** in ≤4 rounds on average. Simple programs (levels 1–3) solve in 2 rounds / ~10 queries. Hard programs with anonymized labels (level 4) may need up to 9 rounds.
