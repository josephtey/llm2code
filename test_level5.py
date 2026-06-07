"""
Test script for Level 5 programs.
Verifies that all Level 5 programs work correctly with their eval sets.
"""

from programs import get_programs_by_level
from eval_sets import load_eval_set
import json


def test_program(program):
    """Test a single program against its eval set."""
    print(f"\nTesting {program.name}...")

    # Load eval set
    eval_path = f"eval_sets/{program.name}_eval.json"
    try:
        eval_set = load_eval_set(eval_path)
    except FileNotFoundError:
        print(f"  ERROR: Eval set not found at {eval_path}")
        return False

    # Compile ground truth
    namespace = {}
    try:
        exec(program.ground_truth, namespace)
        solution_func = namespace['solution']
    except Exception as e:
        print(f"  ERROR: Failed to compile ground truth: {e}")
        return False

    # Test all cases
    num_passed = 0
    num_failed = 0
    for inputs, expected_output in eval_set:
        try:
            actual_output = solution_func(*inputs)
            if actual_output == expected_output:
                num_passed += 1
            else:
                num_failed += 1
                if num_failed <= 3:  # Only show first 3 failures
                    print(f"  FAIL: {inputs} -> expected {expected_output}, got {actual_output}")
        except Exception as e:
            num_failed += 1
            if num_failed <= 3:
                print(f"  ERROR on {inputs}: {e}")

    print(f"  Passed: {num_passed}/{len(eval_set)} ({100*num_passed/len(eval_set):.1f}%)")

    # Test curated examples
    for n in [10, 25, 50]:
        curated_path = f"eval_sets/{program.name}_curated_{n}.json"
        try:
            with open(curated_path, 'r') as f:
                data = json.load(f)
            print(f"  Found curated_{n} with {len(data['examples'])} examples")
        except FileNotFoundError:
            print(f"  WARNING: Curated_{n} not found")

    # Test prompt generation
    try:
        prompt = program.get_prompt_with_examples(10)
        if "Examples:" in prompt and "solution(" in prompt:
            print(f"  Prompt generation works (length: {len(prompt)} chars)")
        else:
            print(f"  WARNING: Prompt may be malformed")
    except Exception as e:
        print(f"  ERROR generating prompt: {e}")
        return False

    return num_failed == 0


def main():
    print("="*80)
    print("Testing Level 5 Programs")
    print("="*80)

    level5_programs = get_programs_by_level(5)

    if len(level5_programs) == 0:
        print("ERROR: No Level 5 programs found!")
        return

    print(f"\nFound {len(level5_programs)} Level 5 programs:")
    for prog in level5_programs:
        print(f"  - {prog.name}: {prog.description}")

    all_passed = True
    for program in level5_programs:
        passed = test_program(program)
        if not passed:
            all_passed = False

    print("\n" + "="*80)
    if all_passed:
        print("✓ All Level 5 programs passed tests!")
    else:
        print("✗ Some Level 5 programs had failures")
    print("="*80)


if __name__ == "__main__":
    main()
