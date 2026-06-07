# Level 5 Programs - Implementation Summary

## Overview
Successfully added 6 new Level 5 programs to the lm2code pipeline. All programs feature decision-tree logic, loops (for/while), dictionaries, and diverse data structures with fully anonymized outputs.

## New Programs

### 1. count_pattern
- **Description**: Count occurrences of a value in a list and return category code
- **Features**: For loop, list iteration, counting
- **Outputs**: M0, M1, M2, M3, M4 (based on count ranges)
- **Parameters**: `lst` (list), `target` (value to count)
- **Test Cases**: 85 eval cases, curated sets for 10/25/50/85 examples

### 2. dict_value_lookup
- **Description**: Look up key in dictionary and categorize result
- **Features**: Dictionary operations, conditionals
- **Outputs**: N0, N1, N2, N3, N4, N5 (based on key presence and value ranges)
- **Parameters**: `d` (dictionary), `key` (key to lookup)
- **Test Cases**: 90 eval cases, curated sets for 10/25/50/90 examples

### 3. sequence_checker
- **Description**: Check if list has specific sequence properties
- **Features**: For loop with break, list indexing, strict ordering checks
- **Outputs**: P0, P1, P2, P3 (empty, increasing, decreasing, neither)
- **Parameters**: `lst` (list of numbers)
- **Test Cases**: 84 eval cases, curated sets for 10/25/50/84 examples

### 4. nested_sum
- **Description**: Sum all numbers in nested list structure
- **Features**: Nested for loops, 2D list iteration
- **Outputs**: W1, W2, W3, W4, W5 (based on total sum ranges)
- **Parameters**: `nested_lst` (list of lists)
- **Test Cases**: 87 eval cases, curated sets for 10/25/50/87 examples

### 5. dict_overlap
- **Description**: Check overlap between two dictionaries
- **Features**: For loop, dictionary operations, list operations
- **Outputs**: V0, V1, V2, V3, V4 (based on number of common keys)
- **Parameters**: `d1` (dict), `d2` (dict)
- **Test Cases**: 85 eval cases, curated sets for 10/25/50/85 examples

### 6. string_char_counter
- **Description**: Count specific character in string using while loop
- **Features**: While loop, string iteration, character counting
- **Outputs**: K0, K1, K2, K3, K4 (based on count ranges)
- **Parameters**: `s` (string), `char` (character to count)
- **Test Cases**: 87 eval cases, curated sets for 10/25/50/87 examples

## Technical Details

### Anonymization
All outputs use arbitrary alphanumeric codes (M0-M4, N0-N5, P0-P3, W1-W5, V0-V4, K0-K4) that provide no semantic hints about the program's purpose.

### Loop Usage
- **For loops**: count_pattern, sequence_checker, nested_sum, dict_overlap
- **While loops**: string_char_counter
- **Nested loops**: nested_sum (nested for loops)

### Data Structures
- **Lists**: count_pattern, sequence_checker, dict_overlap
- **Nested lists**: nested_sum
- **Dictionaries**: dict_value_lookup, dict_overlap
- **Strings**: string_char_counter

### Decision Trees
All programs feature decision-tree logic with multiple branches:
- count_pattern: 5 output categories based on count ranges
- dict_value_lookup: 6 output categories (key presence + value ranges)
- sequence_checker: 4 output categories (empty, increasing, decreasing, neither)
- nested_sum: 5 output categories based on sum ranges
- dict_overlap: 5 output categories based on overlap count
- string_char_counter: 5 output categories based on count ranges

## Files Modified

### programs.py
- Added `LEVEL5_PROGRAMS` list with 6 new Program definitions
- Updated `ALL_PROGRAMS` registry to include Level 5 programs

### eval_sets.py
- Added Level 5 handling in `generate_eval_set()`
- Created `_generate_loop_tests()` function with comprehensive test generation for all 6 programs
- Each program has targeted test generation ensuring all output branches are covered

## Generated Files

### Eval Sets (eval_sets/)
- `count_pattern_eval.json` (85 test cases)
- `dict_value_lookup_eval.json` (90 test cases)
- `sequence_checker_eval.json` (84 test cases)
- `nested_sum_eval.json` (87 test cases)
- `dict_overlap_eval.json` (85 test cases)
- `string_char_counter_eval.json` (87 test cases)

### Curated Examples (eval_sets/)
For each program: `{program}_curated_{n}.json` where n = 10, 25, 50, and max available
- Curated sets maximize output variance
- Pre-computed for reproducibility across training runs

## Testing

All programs tested successfully:
- ✓ 100% pass rate on all eval sets
- ✓ Curated examples generated correctly for 10/25/50
- ✓ Prompt generation works correctly
- ✓ All outputs are anonymized
- ✓ All programs use requested features (loops, dictionaries, diverse data structures)

## Usage

### Training with GRPO
```bash
python train_grpo.py --program count_pattern --num-examples 25
python train_grpo.py --level 5 --num-examples 50
```

### Baseline Sampling
```bash
python baseline_sampler.py --program dict_value_lookup --num-samples 100
```

### Quick Test
```bash
python test_level5.py
```

## Design Decisions

1. **Avoided popular algorithms**: No FizzBuzz-style or common interview problems
2. **Diverse loop patterns**: Mix of for loops, while loops, and nested loops
3. **Real data structures**: Dictionaries, nested lists, strings beyond simple lists
4. **Decision-tree complexity**: All programs have 4-6 output branches
5. **Anonymized outputs**: Arbitrary codes (M, N, P, W, V, K series) provide no semantic hints
6. **Comprehensive testing**: Each program has 80+ diverse test cases covering all branches

## Summary Statistics

- **Total Programs**: 6
- **Total Test Cases**: 518 (avg 86.3 per program)
- **Unique Output Categories**: 30 total (5-6 per program)
- **For loops**: 4 programs
- **While loops**: 1 program
- **Nested loops**: 1 program
- **Dictionary usage**: 2 programs
- **Curated Sets**: 24 total (4 sizes × 6 programs)
