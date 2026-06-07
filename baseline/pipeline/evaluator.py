"""
Eval case generation and candidate scoring.
"""

import os
import re
import json
import asyncio
import multiprocessing
from dataclasses import dataclass, field

import anthropic

from oracle import GroundTruthOracle, LLMOracle

_DEFAULT_RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


# ---------------------------------------------------------------------------
# Config + Result
# ---------------------------------------------------------------------------

@dataclass
class EvalConfig:
    n_eval_cases: int = 100
    diversity_model: str = "claude-sonnet-4-6"
    anthropic_api_key: str = field(
        default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY", "")
    )


@dataclass
class ScoreResult:
    pass_rate: float
    passed: int
    total: int


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

def _build_gt_prompt(spec, source_code: str) -> str:
    param_desc = ", ".join(f"{name}: {typ}" for name, typ in spec.params)
    return f"""You are generating test cases for a hidden Python function with this signature:
{spec.signature}

Here is the actual implementation (use it to understand the function's behavior):
```python
{source_code}
```

Generate exactly {100} diverse test cases that thoroughly cover:
- Normal/typical inputs
- Edge cases (zeros, empty lists, boundary values)
- Values that trigger each branch in the code
- Large and negative values where applicable
- All distinct output categories

Return ONLY a JSON object with this exact structure:
{{
  "test_cases": [
    {{"inputs": [<arg1>, <arg2>, ...]}},
    ...
  ]
}}

Each "inputs" list should contain the argument values in order ({param_desc}).
Do NOT include expected_output — just the inputs. Return exactly 100 items."""


def _build_llm_diversity_prompt(spec, n: int) -> str:
    return f"""Generate {n} diverse inputs to use as test cases for a hidden function with this signature:
{spec.signature}

The inputs should cover a wide range of values including:
- Typical values
- Edge cases and boundary values
- Short and long inputs (if applicable)
- Special characters and corner cases (if applicable)

Return ONLY a JSON object:
{{
  "test_cases": [
    {{"inputs": [<arg1>, <arg2>, ...]}},
    ...
  ]
}}

Return exactly {n} items with input values in argument order."""


# ---------------------------------------------------------------------------
# Ground truth execution helpers
# ---------------------------------------------------------------------------

def _gt_worker(args):
    """Worker: exec source code and return result for given inputs."""
    source_code, inputs = args
    try:
        namespace = {}
        exec(source_code, namespace)  # nosec
        output = namespace["solution"](*inputs)
        return {"inputs": inputs, "expected_output": output, "error": None}
    except Exception as e:
        return {"inputs": inputs, "expected_output": None, "error": str(e)}


def _run_ground_truth_batch(source_code: str, inputs_list: list) -> list:
    args = [(source_code, inputs) for inputs in inputs_list]
    with multiprocessing.Pool(processes=min(8, len(args))) as pool:
        return pool.map(_gt_worker, args)


# ---------------------------------------------------------------------------
# Eval case generation
# ---------------------------------------------------------------------------

async def generate_eval_cases(
    spec,
    config: EvalConfig,
    results_dir: str = None,
    force: bool = False,
) -> list:
    """Generate eval test cases for spec.

    - GroundTruthOracle: asks Claude for diverse inputs, runs ground truth for outputs.
    - LLMOracle: asks Claude for diverse inputs, queries oracle for outputs.

    Saves to {results_dir}/eval_cases/{spec.name}_eval.json.
    Returns list of {"inputs": ..., "expected_output": ...} dicts.
    """
    if results_dir is None:
        results_dir = _DEFAULT_RESULTS_DIR

    out_dir = os.path.join(results_dir, "eval_cases")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{spec.name}_eval.json")

    if os.path.exists(out_path) and not force:
        print(f"  [skip] {spec.name} — eval cases already exist")
        with open(out_path) as f:
            data = json.load(f)
        return data["test_cases"]

    client = anthropic.AsyncAnthropic(api_key=config.anthropic_api_key)

    if isinstance(spec.oracle, GroundTruthOracle):
        test_cases = await _generate_gt_eval_cases(spec, config, client)
    elif isinstance(spec.oracle, LLMOracle):
        test_cases = await _generate_llm_eval_cases(spec, config, client)
    else:
        raise ValueError(f"Unknown oracle type: {type(spec.oracle)}")

    output = {"program": spec.name, "test_cases": test_cases}
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"  [done] {spec.name} — {len(test_cases)} eval cases saved")
    return test_cases


async def _generate_gt_eval_cases(spec, config: EvalConfig, client) -> list:
    """Generate eval cases for a GroundTruthOracle program."""
    source_code = spec.oracle.source_code
    prompt = _build_gt_prompt(spec, source_code)

    print(f"  [gen]  {spec.name} — querying Claude for input suggestions...")
    response = await client.messages.create(
        model=config.diversity_model,
        max_tokens=4096,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()

    json_match = re.search(r'\{[\s\S]*\}', raw)
    if not json_match:
        raise ValueError(f"No JSON found in response for {spec.name}")
    parsed = json.loads(json_match.group())
    inputs_list = [tc["inputs"] for tc in parsed["test_cases"]]

    print(f"  [exec] {spec.name} — running ground truth on {len(inputs_list)} inputs...")
    results = _run_ground_truth_batch(source_code, inputs_list)
    valid = [r for r in results if r["error"] is None]
    print(f"  [exec] {spec.name} — {len(valid)}/{len(results)} valid")
    return valid


async def _generate_llm_eval_cases(spec, config: EvalConfig, client) -> list:
    """Generate eval cases for an LLMOracle program."""
    prompt = _build_llm_diversity_prompt(spec, config.n_eval_cases)

    print(f"  [gen]  {spec.name} — querying Claude for diverse inputs...")
    response = await client.messages.create(
        model=config.diversity_model,
        max_tokens=4096,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()

    json_match = re.search(r'\{[\s\S]*\}', raw)
    if not json_match:
        raise ValueError(f"No JSON found in response for {spec.name}")
    parsed = json.loads(json_match.group())
    inputs_list = [tc["inputs"] for tc in parsed["test_cases"]]

    print(f"  [oracle] {spec.name} — querying oracle for {len(inputs_list)} outputs...")
    oracle_sem = asyncio.Semaphore(20)
    results = await spec.oracle.query_batch(inputs_list, oracle_sem)
    valid = [r for r in results if r["error"] is None and r["expected_output"] is not None]
    print(f"  [oracle] {spec.name} — {len(valid)}/{len(results)} valid")
    return valid


# ---------------------------------------------------------------------------
# Candidate scoring
# ---------------------------------------------------------------------------

def _score_worker(args):
    code, inputs, expected = args
    try:
        namespace = {}
        exec(code, namespace)  # nosec
        output = namespace["solution"](*inputs)
        passed = output == expected
        return {"inputs": inputs, "expected": expected, "actual": output, "passed": passed, "error": None}
    except Exception as e:
        return {"inputs": inputs, "expected": expected, "actual": None, "passed": False, "error": str(e)}


def score_candidate(candidate_code: str, test_cases: list) -> ScoreResult:
    """Score a candidate program against test cases."""
    if not candidate_code or not test_cases:
        return ScoreResult(pass_rate=0.0, passed=0, total=len(test_cases))

    args = [(candidate_code, tc["inputs"], tc["expected_output"]) for tc in test_cases]
    with multiprocessing.Pool(processes=min(8, len(args))) as pool:
        results = pool.map(_score_worker, args)

    passed = sum(1 for r in results if r["passed"])
    return ScoreResult(
        pass_rate=passed / len(results) if results else 0.0,
        passed=passed,
        total=len(results),
    )
