"""
Inference agent loop: LLM queries oracle for I/O pairs, proposes candidate programs,
stops when confident or after max_rounds.
"""

import os
import re
import json
import asyncio
import multiprocessing
from dataclasses import dataclass, field
from typing import Any

import anthropic

_DEFAULT_RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


# ---------------------------------------------------------------------------
# Config + Result
# ---------------------------------------------------------------------------

@dataclass
class InferenceConfig:
    agent_model: str = "claude-sonnet-4-6"
    max_rounds: int = 10
    max_queries_per_round: int = 50
    temperature: float = 0.3
    stop_on_consecutive_passing: int = 2
    anthropic_api_key: str = field(
        default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY", "")
    )


@dataclass
class InferenceResult:
    final_candidate: str
    rounds_used: int
    total_queries: int
    stop_reason: str          # "submitted" | "consecutive_passing" | "max_rounds"
    rounds_log: list


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

def _build_prompt(
    spec,
    accumulated_examples: list,
    previous_candidate: str | None,
    previous_candidate_failures: list,
    round_num: int,
    max_rounds: int,
    max_queries: int,
) -> str:
    param_names = [p[0] for p in spec.params]

    if accumulated_examples:
        lines = [
            f"  solution({', '.join(repr(x) for x in ex['inputs'])}) -> {repr(ex['expected_output'])}"
            for ex in accumulated_examples
        ]
        examples_str = "\n".join(lines)
    else:
        examples_str = "  (none yet)"

    prev_str = ""
    if previous_candidate:
        prev_str = f"\nYour previous candidate program was:\n```python\n{previous_candidate}\n```\n"
        if previous_candidate_failures:
            fail_lines = [
                f"  solution({', '.join(repr(x) for x in ex['inputs'])}) -> {repr(ex['expected_output'])}"
                for ex in previous_candidate_failures
            ]
            prev_str += (
                f"\nYour previous candidate was WRONG on these "
                f"{len(previous_candidate_failures)} known input→output pairs:\n"
                + "\n".join(fail_lines) + "\n"
            )
        else:
            prev_str += "\nYour previous candidate passed all known input→output pairs.\n"

    return f"""You are trying to infer a hidden Python function called `solution` with this signature:
{spec.signature}

You will do this iteratively by requesting specific inputs and observing the outputs.

Round: {round_num}/{max_rounds}

All input→output pairs observed so far:
{examples_str}
{prev_str}
Your task:
1. Request up to {max_queries} specific input values to probe the hidden function. Choose inputs that are most informative for distinguishing between competing hypotheses. Be strategic — probe edge cases and boundary values.
2. Propose your best candidate `solution` function based on observed data.
3. Set "submit" to true ONLY if you are ready to submit your final answer. WARNING: setting submit to true ends the game immediately — you will receive no more queries and no further chances to revise. Only submit when your candidate correctly produces the right output for every input→output pair listed above AND you are confident it generalises correctly.

Respond in exactly this format:

SUBMIT: true/false
REASONING: your brief reasoning here
QUERIES:
{', '.join(f'<{p}>' for p in param_names)} (one input per line as a Python tuple or value)
END_QUERIES
CANDIDATE:
def solution({', '.join(param_names)}):
    ...
END_CANDIDATE

Rules:
- QUERIES section: list each query on its own line as a Python literal. For single-arg functions, just the value (e.g. "hello" or 42). For multi-arg, use comma-separated values (e.g. 1, 2).
- CANDIDATE: full Python function definition
- Set SUBMIT: true only when your candidate passes all known input→output pairs above"""


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def _parse_response(raw: str) -> dict:
    submit_match = re.search(r'^SUBMIT:\s*(true|false)', raw, re.MULTILINE | re.IGNORECASE)
    submit = submit_match.group(1).lower() == "true" if submit_match else False

    reasoning_match = re.search(r'^REASONING:\s*(.+)', raw, re.MULTILINE)
    reasoning = reasoning_match.group(1).strip() if reasoning_match else ""

    cand_match = re.search(r'^CANDIDATE:\s*\n([\s\S]*?)^END_CANDIDATE', raw, re.MULTILINE)
    candidate = cand_match.group(1).strip() if cand_match else ""

    queries_match = re.search(r'^QUERIES:\s*\n([\s\S]*?)^END_QUERIES', raw, re.MULTILINE)
    queries = []
    if queries_match:
        for line in queries_match.group(1).splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                val = eval(f"({line},)", {"__builtins__": {}})  # nosec — parse as Python tuple
                queries.append(list(val))
            except Exception:
                pass

    if not queries and not candidate:
        raise ValueError("Could not extract queries or candidate from response")

    return {"submit": submit, "reasoning": reasoning, "candidate": candidate, "queries": queries}


# ---------------------------------------------------------------------------
# Candidate evaluation (multiprocessing)
# ---------------------------------------------------------------------------

def _eval_worker(args):
    code, inputs, expected = args
    try:
        namespace = {}
        exec(code, namespace)  # nosec
        output = namespace["solution"](*inputs)
        return output == expected
    except Exception:
        return False


def _check_candidate(code: str, examples: list) -> tuple[bool, list]:
    """Check candidate against examples. Returns (passes_all, failure_list)."""
    if not code or not examples:
        return False, []
    args = [(code, ex["inputs"], ex["expected_output"]) for ex in examples]
    with multiprocessing.Pool(processes=min(4, len(args))) as pool:
        results = pool.map(_eval_worker, args)
    passes_all = all(results)
    failures = [ex for ex, passed in zip(examples, results) if not passed]
    return passes_all, failures


# ---------------------------------------------------------------------------
# Main inference loop
# ---------------------------------------------------------------------------

async def run_inference(
    spec,
    config: InferenceConfig,
    results_dir: str = None,
    force: bool = False,
) -> InferenceResult:
    """Run active inference loop for spec.

    Saves log to {results_dir}/inference/{spec.name}_inference.json.
    Returns cached result if it exists and force=False.
    """
    if results_dir is None:
        results_dir = _DEFAULT_RESULTS_DIR

    out_dir = os.path.join(results_dir, "inference")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{spec.name}_inference.json")

    if os.path.exists(out_path) and not force:
        print(f"  [skip] {spec.name} — inference already exists")
        with open(out_path) as f:
            data = json.load(f)
        return InferenceResult(
            final_candidate=data.get("final_candidate", ""),
            rounds_used=data.get("rounds_used", 0),
            total_queries=data.get("total_queries", 0),
            stop_reason=data.get("stop_reason", "unknown"),
            rounds_log=data.get("rounds_log", []),
        )

    client = anthropic.AsyncAnthropic(api_key=config.anthropic_api_key)
    oracle_sem = asyncio.Semaphore(20)

    accumulated_examples: list = []
    previous_candidate: str | None = None
    previous_failures: list = []
    consecutive_passing = 0
    rounds_log: list = []
    total_queries = 0
    final_candidate = ""

    print(f"  [start] {spec.name}")

    for round_num in range(1, config.max_rounds + 1):
        prompt = _build_prompt(
            spec, accumulated_examples, previous_candidate, previous_failures,
            round_num, config.max_rounds, config.max_queries_per_round,
        )

        response = await client.messages.create(
            model=config.agent_model,
            max_tokens=2048,
            temperature=config.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()

        try:
            parsed = _parse_response(raw)
        except ValueError as e:
            print(f"  [warn] {spec.name} round {round_num}: {e}")
            rounds_log.append({"round": round_num, "error": str(e), "raw_response": raw[:500]})
            break

        submit = parsed["submit"]
        candidate = parsed["candidate"]
        queries = parsed["queries"]

        # Run queries against oracle (skip if submitting)
        new_examples: list = []
        if queries and not submit:
            query_results = await spec.oracle.query_batch(queries, oracle_sem)
            total_queries += len(queries)
            for res in query_results:
                if res["error"] is None and res["expected_output"] is not None:
                    new_examples.append({
                        "inputs": res["inputs"],
                        "expected_output": res["expected_output"],
                    })
            accumulated_examples.extend(new_examples)

        # Check candidate against all accumulated examples
        passes_all = False
        pass_count = 0
        previous_failures = []
        if candidate and accumulated_examples:
            passes_all, previous_failures = _check_candidate(candidate, accumulated_examples)
            pass_count = len(accumulated_examples) - len(previous_failures)

        if passes_all:
            consecutive_passing += 1
        else:
            consecutive_passing = 0

        round_log = {
            "round": round_num,
            "queries_requested": queries,
            "new_examples": new_examples,
            "candidate": candidate,
            "submit": submit,
            "reasoning": parsed["reasoning"],
            "passes_all_accumulated": passes_all,
            "pass_count": pass_count,
            "total_accumulated": len(accumulated_examples),
            "consecutive_passing_rounds": consecutive_passing,
        }
        rounds_log.append(round_log)
        previous_candidate = candidate
        final_candidate = candidate

        print(
            f"  [{spec.name}] round {round_num}: {len(new_examples)} new examples, "
            f"passes_all={passes_all}, submit={submit}, consecutive={consecutive_passing}"
        )

        if submit:
            print(f"  [stop] {spec.name}: submitted after round {round_num}")
            break
        if consecutive_passing >= config.stop_on_consecutive_passing:
            print(f"  [stop] {spec.name}: {config.stop_on_consecutive_passing} consecutive passing rounds")
            break

    stop_reason = (
        "submitted" if (rounds_log and rounds_log[-1].get("submit"))
        else "consecutive_passing" if consecutive_passing >= config.stop_on_consecutive_passing
        else "max_rounds"
    )

    result_data = {
        "program": spec.name,
        "final_candidate": final_candidate,
        "rounds_used": len(rounds_log),
        "total_queries": total_queries,
        "total_examples": len(accumulated_examples),
        "stop_reason": stop_reason,
        "rounds_log": rounds_log,
    }
    with open(out_path, "w") as f:
        json.dump(result_data, f, indent=2)

    return InferenceResult(
        final_candidate=final_candidate,
        rounds_used=len(rounds_log),
        total_queries=total_queries,
        stop_reason=stop_reason,
        rounds_log=rounds_log,
    )
