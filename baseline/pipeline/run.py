"""
CLI entry point for the program inference pipeline.

Usage:
  python run.py --program fizzbuzz_single
  python run.py --level 4
  python run.py --all
  python run.py --list
"""

import os
import sys
import json
import asyncio
import argparse

# Set before importing transformers/torch-adjacent libs
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Ensure pipeline package is importable
sys.path.insert(0, os.path.dirname(__file__))

from program import ALL_SPECS, get_program, get_programs_by_level
from inference import InferenceConfig, run_inference
from evaluator import EvalConfig, generate_eval_cases, score_candidate

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
SCORES_PATH = os.path.join(RESULTS_DIR, "scores.json")


# ---------------------------------------------------------------------------
# Per-program pipeline
# ---------------------------------------------------------------------------

async def run_program(
    spec,
    inf_config: InferenceConfig,
    eval_config: EvalConfig,
    force: bool = False,
    skip_eval_gen: bool = False,
) -> dict:
    print(f"\n=== {spec.name} (level {spec.level}) ===")

    # Step 1: Generate eval cases
    if skip_eval_gen:
        eval_path = os.path.join(RESULTS_DIR, "eval_cases", f"{spec.name}_eval.json")
        if os.path.exists(eval_path):
            with open(eval_path) as f:
                test_cases = json.load(f)["test_cases"]
            print(f"  [skip-eval-gen] loaded {len(test_cases)} existing eval cases")
        else:
            print(f"  [warn] no eval cases found at {eval_path}, generating anyway...")
            test_cases = await generate_eval_cases(spec, eval_config, RESULTS_DIR, force=force)
    else:
        test_cases = await generate_eval_cases(spec, eval_config, RESULTS_DIR, force=force)

    # Step 2: Run inference
    inf_result = await run_inference(spec, inf_config, RESULTS_DIR, force=force)

    # Step 3: Score candidate
    score = score_candidate(inf_result.final_candidate, test_cases)

    print(
        f"  => pass={score.pass_rate:.1%} ({score.passed}/{score.total})  "
        f"rounds={inf_result.rounds_used}  queries={inf_result.total_queries}  "
        f"stop={inf_result.stop_reason}"
    )

    return {
        "program": spec.name,
        "level": spec.level,
        "pass_rate": score.pass_rate,
        "passed": score.passed,
        "total": score.total,
        "rounds_used": inf_result.rounds_used,
        "total_queries": inf_result.total_queries,
        "stop_reason": inf_result.stop_reason,
        "final_candidate": inf_result.final_candidate,
    }


async def run_programs(
    specs: list,
    inf_config: InferenceConfig,
    eval_config: EvalConfig,
    force: bool = False,
    skip_eval_gen: bool = False,
):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    scores = {}
    if os.path.exists(SCORES_PATH):
        with open(SCORES_PATH) as f:
            scores = json.load(f)

    for spec in specs:
        try:
            result = await run_program(spec, inf_config, eval_config, force, skip_eval_gen)
            scores[spec.name] = result
            # Save after each program
            with open(SCORES_PATH, "w") as f:
                json.dump(scores, f, indent=2)
        except Exception as e:
            print(f"  [ERROR] {spec.name}: {e}")
            import traceback
            traceback.print_exc()

    return scores


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_summary(scores: dict):
    if not scores:
        return
    print("\n=== Summary by Level ===")
    by_level = {}
    for name, r in scores.items():
        level = r["level"]
        by_level.setdefault(level, []).append(r)

    for level in sorted(by_level.keys(), key=str):
        progs = by_level[level]
        avg_pass = sum(p["pass_rate"] for p in progs) / len(progs)
        avg_rounds = sum(p["rounds_used"] for p in progs) / len(progs)
        print(f"  Level {level}: avg_pass={avg_pass:.1%}  avg_rounds={avg_rounds:.1f}  n={len(progs)}")

    total = list(scores.values())
    overall = sum(p["pass_rate"] for p in total) / len(total)
    print(f"\n  Overall: avg_pass={overall:.1%}  n={len(total)}")


def main():
    parser = argparse.ArgumentParser(
        description="Infer hidden Python functions via active I/O querying."
    )
    parser.add_argument("--program", type=str, default=None,
                        help="Run inference on a single program by name")
    parser.add_argument("--level", type=int, default=None,
                        help="Run all programs at a given level (1-4)")
    parser.add_argument("--all", action="store_true",
                        help="Run all 20 ground-truth programs")
    parser.add_argument("--list", action="store_true",
                        help="List all available programs and exit")
    parser.add_argument("--max-rounds", type=int, default=None,
                        help="Override InferenceConfig.max_rounds (default 10)")
    parser.add_argument("--max-queries", type=int, default=None,
                        help="Override InferenceConfig.max_queries_per_round (default 50)")
    parser.add_argument("--agent", type=str, default=None,
                        help="Override inference agent model (default claude-sonnet-4-6)")
    parser.add_argument("--force", action="store_true",
                        help="Re-run even if cached results exist")
    parser.add_argument("--skip-eval-gen", action="store_true",
                        help="Skip generating new eval cases (use existing)")
    args = parser.parse_args()

    # --list
    if args.list:
        print("Available programs:")
        by_level = {}
        for name, spec in ALL_SPECS.items():
            by_level.setdefault(spec.level, []).append(name)
        for level in sorted(by_level.keys(), key=str):
            names = by_level[level]
            print(f"  Level {level}: {', '.join(names)}")
        return

    # Build inference config
    inf_config = InferenceConfig()
    if args.max_rounds is not None:
        inf_config.max_rounds = args.max_rounds
    if args.max_queries is not None:
        inf_config.max_queries_per_round = args.max_queries
    if args.agent is not None:
        inf_config.agent_model = args.agent

    eval_config = EvalConfig()

    # Select programs
    if args.program:
        specs = [get_program(args.program)]
    elif args.level is not None:
        specs = get_programs_by_level(args.level)
        if not specs:
            print(f"No programs found at level {args.level}")
            return
    elif args.all:
        from program import BUILTIN_PROGRAMS
        specs = list(BUILTIN_PROGRAMS.values())
    else:
        parser.print_help()
        return

    print(f"Running pipeline for {len(specs)} program(s)...")
    scores = asyncio.run(run_programs(specs, inf_config, eval_config, args.force, args.skip_eval_gen))
    print_summary(scores)
    print(f"\nScores saved to {SCORES_PATH}")


if __name__ == "__main__":
    main()
