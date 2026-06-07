"""
ProgramSpec dataclass + all built-in program definitions (levels 1-4 + LLM example).
"""

import os
import sys
from dataclasses import dataclass, field

# Make ground_truth package importable from ../../ground_truth/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ground_truth.programs import ALL_PROGRAMS

from oracle import GroundTruthOracle, LLMOracle

# ---------------------------------------------------------------------------
# Type signatures for all 20 built-in programs
# ---------------------------------------------------------------------------

_TYPE_SIGNATURES = {
    # Level 1
    "add":        {"params": [("a", "int"), ("b", "int")],       "returns": "int",       "level": 1, "sig": "solution(a: int, b: int) -> int"},
    "subtract":   {"params": [("a", "int"), ("b", "int")],       "returns": "int",       "level": 1, "sig": "solution(a: int, b: int) -> int"},
    "divide":     {"params": [("a", "int"), ("b", "int")],       "returns": "float",     "level": 1, "sig": "solution(a: int, b: int) -> float"},
    "multiply":   {"params": [("a", "int"), ("b", "int")],       "returns": "int",       "level": 1, "sig": "solution(a: int, b: int) -> int"},
    "a_plus_2b":  {"params": [("a", "int"), ("b", "int")],       "returns": "int",       "level": 1, "sig": "solution(a: int, b: int) -> int"},
    "a_mod_2":    {"params": [("a", "int"), ("b", "int")],       "returns": "int",       "level": 1, "sig": "solution(a: int, b: int) -> int"},
    # Level 2
    "greater_than":     {"params": [("a", "int"), ("b", "int")], "returns": "bool",      "level": 2, "sig": "solution(a: int, b: int) -> bool"},
    "less_than":        {"params": [("a", "int"), ("b", "int")], "returns": "bool",      "level": 2, "sig": "solution(a: int, b: int) -> bool"},
    "spam_classifier":  {"params": [("a", "int"), ("b", "int")], "returns": "str",       "level": 2, "sig": "solution(a: int, b: int) -> str"},
    "max":              {"params": [("a", "int"), ("b", "int")], "returns": "int",       "level": 2, "sig": "solution(a: int, b: int) -> int"},
    "min":              {"params": [("a", "int"), ("b", "int")], "returns": "int",       "level": 2, "sig": "solution(a: int, b: int) -> int"},
    # Level 3
    "sum_list":    {"params": [("lst", "list[int]")],            "returns": "int",       "level": 3, "sig": "solution(lst: list[int]) -> int"},
    "count_evens": {"params": [("lst", "list[int]")],            "returns": "int",       "level": 3, "sig": "solution(lst: list[int]) -> int"},
    "max_of_list": {"params": [("lst", "list[int]")],            "returns": "int",       "level": 3, "sig": "solution(lst: list[int]) -> int"},
    # Level 4
    "categorize_number":  {"params": [("n", "int")],                              "returns": "str",       "level": 4, "sig": "solution(n: int) -> str"},
    "grade_calculator":   {"params": [("x", "int"), ("y", "int")],               "returns": "str",       "level": 4, "sig": "solution(x: int, y: int) -> str"},
    "fizzbuzz_single":    {"params": [("n", "int")],                              "returns": "str or int","level": 4, "sig": "solution(n: int) -> str or int"},
    "rock_paper_scissors":{"params": [("x", "str"), ("y", "str")],               "returns": "str",       "level": 4, "sig": "solution(x: str, y: str) -> str"},
    "triangle_type":      {"params": [("x", "int"), ("y", "int"), ("z", "int")], "returns": "str",       "level": 4, "sig": "solution(x: int, y: int, z: int) -> str"},
    "season_from_month":  {"params": [("n", "int")],                              "returns": "str",       "level": 4, "sig": "solution(n: int) -> str"},
}


# ---------------------------------------------------------------------------
# ProgramSpec
# ---------------------------------------------------------------------------

@dataclass
class ProgramSpec:
    name: str
    signature: str           # e.g. "solution(a: int, b: int) -> int"
    params: list             # e.g. [("a", "int"), ("b", "int")]
    oracle: object           # GroundTruthOracle or LLMOracle
    level: object            # int 1-4 or "llm"
    description: str = ""


# ---------------------------------------------------------------------------
# Built-in programs: levels 1-4
# ---------------------------------------------------------------------------

def _make_gt_oracle(name: str) -> GroundTruthOracle:
    return GroundTruthOracle(
        id=name,
        source_code=ALL_PROGRAMS[name].ground_truth,
    )


def _make_builtin(name: str) -> ProgramSpec:
    info = _TYPE_SIGNATURES[name]
    return ProgramSpec(
        name=name,
        signature=info["sig"],
        params=info["params"],
        oracle=_make_gt_oracle(name),
        level=info["level"],
    )


BUILTIN_PROGRAMS: dict[str, ProgramSpec] = {
    name: _make_builtin(name) for name in _TYPE_SIGNATURES
}


# ---------------------------------------------------------------------------
# LLM oracle example: GPT-5 character counter
# ---------------------------------------------------------------------------

COUNT_CHARACTERS_GPT5 = ProgramSpec(
    name="count_characters_gpt5",
    signature="solution(s: str) -> int",
    params=[("s", "str")],
    oracle=LLMOracle(
        id="count_characters_gpt5",
        model="gpt-5",
        prompt_template="Please count the number of characters in this string: '{inputs[0]}'. Reply with only the integer count, nothing else.",
        response_parser=lambda r: int(r.strip()),
    ),
    level="llm",
    description="GPT-5 character counter",
)

ALL_SPECS: dict[str, ProgramSpec] = {
    **BUILTIN_PROGRAMS,
    COUNT_CHARACTERS_GPT5.name: COUNT_CHARACTERS_GPT5,
}


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------

def get_program(name: str) -> ProgramSpec:
    if name not in ALL_SPECS:
        raise KeyError(f"Unknown program: {name!r}. Available: {list(ALL_SPECS)}")
    return ALL_SPECS[name]


def get_programs_by_level(level) -> list[ProgramSpec]:
    return [spec for spec in ALL_SPECS.values() if spec.level == level]
