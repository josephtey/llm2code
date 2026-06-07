# Report: Program Inference via Active I/O Querying

**Experiment**: `program_inference_0308`
**Date**: 2026-03-08

---

## Research Question

Can an LLM infer a hidden Python function solely through iterative input/output probing — with no source code, no description, and only the function signature?

---

## Method

- **20 programs** from levels 1–4 (simple arithmetic through complex decision trees with anonymized output labels)
- **Inference agent**: claude-sonnet-4-6, temperature=0.3
- **Eval case generator**: same model, temperature=0.7; inputs suggested by Claude, outputs computed by running the actual ground truth

Each round, the agent receives the function signature, all accumulated I/O pairs, its previous candidate (with failure feedback), and produces: new queries, a new candidate, and a confidence flag. Early stopping: `submit=True` OR 2 consecutive rounds where the candidate passes all accumulated examples. Max 10 rounds, up to 50 queries/round.

Eval: 100 adversarial test cases per program (inputs suggested by Claude, outputs from ground truth).

---

## Results

### By Level

| Level | Programs | Avg Pass Rate | Avg Rounds | Avg Queries |
|-------|----------|--------------|------------|-------------|
| 1 (arithmetic) | 6 | 95.9% | 2.0 | 13.3 |
| 2 (conditionals) | 5 | 100.0% | 2.4 | 12.0 |
| 3 (list ops) | 3 | 100.0% | 2.3 | 12.7 |
| 4 (complex/anonymized) | 6 | 89.4% | 5.2 | 39.8 |
| **Overall** | **20** | **95.6%** | **3.0** | **22.1** |

### Per-Program Results

| Program | Level | Pass Rate | Rounds | Queries | Stop Reason |
|---------|-------|-----------|--------|---------|-------------|
| add | 1 | 100.0% | 2 | 20 | consecutive_passing |
| subtract | 1 | 100.0% | 2 | 10 | submitted |
| divide | 1 | 100.0% | 2 | 18 | consecutive_passing |
| multiply | 1 | 100.0% | 2 | 10 | submitted |
| a_plus_2b | 1 | 100.0% | 2 | 10 | submitted |
| **a_mod_2** | **1** | **75.2%** | **2** | **10** | submitted |
| greater_than | 2 | 100.0% | 2 | 10 | submitted |
| less_than | 2 | 100.0% | 2 | 10 | submitted |
| spam_classifier | 2 | 100.0% | 3 | 20 | submitted |
| max | 2 | 100.0% | 2 | 10 | submitted |
| min | 2 | 100.0% | 3 | 20 | submitted |
| sum_list | 3 | 100.0% | 2 | 10 | submitted |
| count_evens | 3 | 100.0% | 2 | 10 | submitted |
| max_of_list | 3 | 100.0% | 3 | 18 | submitted |
| categorize_number | 4 | 100.0% | 4 | 30 | submitted |
| **grade_calculator** | **4** | **66.3%** | **8** | **70** | submitted |
| fizzbuzz_single | 4 | 100.0% | 3 | 30 | consecutive_passing |
| **rock_paper_scissors** | **4** | **97.0%** | **3** | **20** | max_rounds |
| **triangle_type** | **4** | **73.0%** | **9** | **80** | submitted |
| season_from_month | 4 | 100.0% | 4 | 29 | submitted |

---

## LLM Oracle Experiment

The pipeline also supports oracles backed by LLMs (where the "hidden function" is a prompt given to another model). Example: GPT-5 character counter.

**Program**: `count_characters_gpt5`
**Oracle**: GPT-5 answering `"Please count the number of characters in this string: '...'. Reply with only the integer count."`
**Result**: 100% pass rate in 4 rounds, 85 queries.

The agent correctly inferred `len(s)` as the underlying computation, despite GPT-5 being the oracle.

---

## Analysis

### What worked
**16 of 20 programs** inferred at ≥97% pass rate. The method is highly effective for:
- All simple arithmetic and conditional programs (levels 1–3): 100% pass rate
- Complex anonymized programs with clear categorical structure: `categorize_number`, `fizzbuzz_single`, `season_from_month` (all 100%)

Most programs required just 2–3 rounds and 10–20 queries to converge.

### Failure modes
- **`a_mod_2`** (75.2%): True function ignores `b`. The agent inferred a plausible but incorrect hypothesis involving both params, converging too early with only 10 queries.
- **`grade_calculator`** (66.3%): Complex anonymized label structure (`T1–T5`). Even 8 rounds / 70 queries were insufficient.
- **`triangle_type`** (73.0%): Anonymized labels + non-trivial triangle inequality logic. Response truncated at round 9.
- **`rock_paper_scissors`** (97.0%): Missed one win condition due to insufficient query coverage.

### Key observations
1. Anonymized labels are the primary challenge for level 4 programs — the agent cannot use domain knowledge.
2. Two-round early stopping occasionally triggers too early (a_mod_2).
3. Failure feedback in prompts significantly helps complex programs (grade_calculator, triangle_type improved substantially versus a version without feedback).

---

## Improvements in this Pipeline vs. Original Experiment

The original experiment used 10 queries/round. This pipeline defaults to **50 queries/round**, which was found to improve hard programs. Failure feedback was already in the original experiment's v2 results.

---

## Conclusion

An LLM can reliably infer hidden programs via active querying: **16/20 programs at ≥97% pass rate** in ≤4 rounds on average. The primary failure mode is complex programs with anonymized labels where the agent either over-fits to an under-determined hypothesis or doesn't probe the right inputs to distinguish competing ones. The method extends naturally to LLM-backed oracles (GPT-5 char counter → 100% pass rate).
