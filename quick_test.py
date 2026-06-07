"""
Quick test script to verify the setup works correctly.

This script tests all components without running the full training.
"""

import os
import sys


def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    try:
        from programs import get_program, ALL_PROGRAMS, get_programs_by_level
        from eval_sets import generate_eval_set
        from reward_calculator import calculate_reward, extract_code_from_response
        print("✓ All modules imported successfully")
        return True
    except Exception as e:
        print(f"✗ Import error: {e}")
        return False


def test_programs():
    """Test program definitions."""
    print("\nTesting program definitions...")
    try:
        from programs import ALL_PROGRAMS, get_programs_by_level

        print(f"  Total programs: {len(ALL_PROGRAMS)}")
        print(f"  Level 1 programs: {len(get_programs_by_level(1))}")
        print(f"  Level 2 programs: {len(get_programs_by_level(2))}")

        for name, prog in ALL_PROGRAMS.items():
            print(f"  - {name}: {prog.description}")

        print("✓ Program definitions OK")
        return True
    except Exception as e:
        print(f"✗ Program test failed: {e}")
        return False


def test_eval_sets():
    """Test eval set generation."""
    print("\nTesting eval set generation...")
    try:
        from programs import get_program
        from eval_sets import generate_eval_set

        program = get_program("add")
        eval_set = generate_eval_set(program, num_evals=10)

        print(f"  Generated {len(eval_set)} test cases for 'add'")
        print(f"  Sample test cases:")
        for i, (inputs, output) in enumerate(eval_set[:3]):
            print(f"    {i+1}. Input: {inputs}, Expected: {output}")

        print("✓ Eval set generation OK")
        return True
    except Exception as e:
        print(f"✗ Eval set test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_reward_calculator():
    """Test reward calculation."""
    print("\nTesting reward calculator...")
    try:
        from programs import get_program
        from eval_sets import generate_eval_set
        from reward_calculator import calculate_reward

        program = get_program("add")
        eval_set = generate_eval_set(program, num_evals=10)

        # Test correct code
        correct_code = """def solution(a, b):
    return a + b"""

        result = calculate_reward(correct_code, eval_set)
        print(f"  Correct implementation: {result['num_passed']}/{result['num_total']} passed")
        print(f"  Reward: {result['reward']:.2f}")

        # Test incorrect code
        incorrect_code = """def solution(a, b):
    return a - b"""

        result = calculate_reward(incorrect_code, eval_set)
        print(f"  Incorrect implementation: {result['num_passed']}/{result['num_total']} passed")
        print(f"  Reward: {result['reward']:.2f}")

        print("✓ Reward calculator OK")
        return True
    except Exception as e:
        print(f"✗ Reward calculator test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_code_extraction():
    """Test code extraction from model responses."""
    print("\nTesting code extraction...")
    try:
        from reward_calculator import extract_code_from_response

        # Test with code block
        response1 = """Here's the solution:

```python
def solution(a, b):
    return a + b
```

This function adds two numbers."""

        code1 = extract_code_from_response(response1)
        print(f"  Extracted from markdown:\n{code1}")

        # Test without code block
        response2 = """def solution(a, b):
    return a + b"""

        code2 = extract_code_from_response(response2)
        print(f"  Extracted from plain text:\n{code2}")

        print("✓ Code extraction OK")
        return True
    except Exception as e:
        print(f"✗ Code extraction test failed: {e}")
        return False


def generate_all_eval_sets():
    """Generate eval sets for all programs."""
    print("\nGenerating eval sets for all programs...")
    try:
        from programs import ALL_PROGRAMS
        from eval_sets import generate_eval_set, save_eval_set

        os.makedirs("eval_sets", exist_ok=True)

        for program_name, program in ALL_PROGRAMS.items():
            eval_set = generate_eval_set(program, num_evals=100)
            filepath = f"eval_sets/{program_name}_eval.json"
            save_eval_set(program, eval_set, filepath)
            print(f"  ✓ Generated {len(eval_set)} test cases for {program_name}")

        print("✓ All eval sets generated")
        return True
    except Exception as e:
        print(f"✗ Eval set generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("="*80)
    print("lm2code Quick Test Suite")
    print("="*80)

    tests = [
        test_imports,
        test_programs,
        test_eval_sets,
        test_reward_calculator,
        test_code_extraction,
    ]

    results = []
    for test in tests:
        results.append(test())

    # Generate eval sets
    print("\n" + "="*80)
    generate_all_eval_sets()

    # Summary
    print("\n" + "="*80)
    print("Test Summary")
    print("="*80)
    passed = sum(results)
    total = len(results)
    print(f"Passed: {passed}/{total}")

    if passed == total:
        print("\n✓ All tests passed! Ready to train.")
        print("\nTo start training, run:")
        print("  python train_grpo.py --program add")
        print("  python train_grpo.py --level 1")
    else:
        print("\n✗ Some tests failed. Please fix the issues before training.")
        sys.exit(1)


if __name__ == "__main__":
    main()
