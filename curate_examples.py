"""
Curate diverse example sets for each program.

This script selects examples from eval_sets with maximum output variance
to create training prompts. It pre-computes sets of 10, 25, 50, and 100 examples.
"""

import json
import os
from typing import List, Dict, Any, Tuple
from collections import defaultdict


def load_eval_set(filepath: str) -> Dict[str, Any]:
    """Load eval set from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def select_diverse_examples(test_cases: List[Dict], n: int) -> List[int]:
    """
    Select n examples with maximum output diversity.

    Strategy:
    1. Group test cases by their output
    2. Select one example from each unique output first (maximize diversity)
    3. If we need more examples, continue cycling through outputs

    Args:
        test_cases: List of test case dicts with 'inputs' and 'expected_output'
        n: Number of examples to select

    Returns:
        List of indices of selected test cases
    """
    # Group test cases by output
    output_groups = defaultdict(list)
    for idx, test_case in enumerate(test_cases):
        output = test_case['expected_output']
        # Convert to string for grouping (handles different types)
        output_key = str(output)
        output_groups[output_key].append(idx)

    selected_indices = []
    unique_outputs = list(output_groups.keys())

    # First pass: select one from each unique output
    for output_key in unique_outputs:
        if len(selected_indices) >= n:
            break
        # Take the first test case with this output
        selected_indices.append(output_groups[output_key][0])

    # If we still need more examples, cycle through outputs again
    if len(selected_indices) < n:
        output_idx = 0
        while len(selected_indices) < n:
            output_key = unique_outputs[output_idx % len(unique_outputs)]
            # Find the next unused test case with this output
            for idx in output_groups[output_key]:
                if idx not in selected_indices:
                    selected_indices.append(idx)
                    break
            output_idx += 1

            # Safety check to avoid infinite loop
            if output_idx > len(test_cases):
                break

    return selected_indices[:n]


def curate_examples_for_program(program_name: str, eval_dir: str = "eval_sets") -> Dict[int, List[Dict]]:
    """
    Curate diverse example sets for a program.

    Args:
        program_name: Name of the program
        eval_dir: Directory containing eval sets

    Returns:
        Dictionary mapping n (10, 25, 50, 100) to list of selected test cases
    """
    eval_path = os.path.join(eval_dir, f"{program_name}_eval.json")

    if not os.path.exists(eval_path):
        print(f"Warning: Eval set not found for {program_name}")
        return {}

    eval_data = load_eval_set(eval_path)
    test_cases = eval_data['test_cases']

    curated_sets = {}

    for n in [10, 25, 50, 100]:
        if n > len(test_cases):
            print(f"Warning: Requested {n} examples but only {len(test_cases)} available for {program_name}")
            n = len(test_cases)

        selected_indices = select_diverse_examples(test_cases, n)
        selected_cases = [test_cases[idx] for idx in selected_indices]
        curated_sets[n] = selected_cases

        # Print diversity statistics
        unique_outputs = len(set(str(tc['expected_output']) for tc in selected_cases))
        print(f"{program_name} - n={n}: {unique_outputs} unique outputs out of {n} examples")

    return curated_sets


def save_curated_examples(program_name: str, curated_sets: Dict[int, List[Dict]], output_dir: str = "eval_sets"):
    """
    Save curated example sets to JSON files.

    Args:
        program_name: Name of the program
        curated_sets: Dictionary mapping n to list of test cases
        output_dir: Directory to save curated sets
    """
    for n, examples in curated_sets.items():
        output_path = os.path.join(output_dir, f"{program_name}_curated_{n}.json")

        data = {
            'program_name': program_name,
            'num_examples': n,
            'examples': examples
        }

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Saved {n} curated examples to {output_path}")


def curate_all_programs():
    """Curate examples for all programs."""
    from programs import ALL_PROGRAMS

    eval_dir = "eval_sets"

    for program_name in ALL_PROGRAMS.keys():
        print(f"\n{'='*80}")
        print(f"Curating examples for: {program_name}")
        print(f"{'='*80}")

        curated_sets = curate_examples_for_program(program_name, eval_dir)

        if curated_sets:
            save_curated_examples(program_name, curated_sets, eval_dir)


if __name__ == "__main__":
    curate_all_programs()
