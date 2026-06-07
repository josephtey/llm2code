"""
Example usage of lm2code components.

This demonstrates how to use the individual components without running full training.
"""

def example_1_inspect_program():
    """Example 1: Inspect a program definition."""
    print("="*80)
    print("Example 1: Inspect a Program")
    print("="*80)

    from programs import get_program

    program = get_program("add")

    print(f"Name: {program.name}")
    print(f"Description: {program.description}")
    print(f"Level: {program.level}")
    print(f"\nGround Truth:")
    print(program.ground_truth)
    print(f"\nPrompt:")
    print(program.prompt_template)
    print()


def example_2_generate_and_inspect_eval_set():
    """Example 2: Generate and inspect evaluation set."""
    print("="*80)
    print("Example 2: Generate Evaluation Set")
    print("="*80)

    from programs import get_program
    from eval_sets import generate_eval_set

    program = get_program("spam_classifier")
    eval_set = generate_eval_set(program, num_evals=20)

    print(f"Generated {len(eval_set)} test cases for '{program.name}'")
    print(f"\nFirst 10 test cases:")

    spam_count = 0
    not_spam_count = 0

    for i, (inputs, output) in enumerate(eval_set[:10]):
        print(f"{i+1:2d}. Input: a={inputs[0]:4d}, b={inputs[1]:4d} -> {output}")
        if output == "SPAM":
            spam_count += 1
        else:
            not_spam_count += 1

    print(f"\nBranch coverage (first 10): SPAM={spam_count}, NOT SPAM={not_spam_count}")
    print()


def example_3_test_correct_code():
    """Example 3: Test correct code implementation."""
    print("="*80)
    print("Example 3: Test Correct Implementation")
    print("="*80)

    from programs import get_program
    from eval_sets import generate_eval_set
    from reward_calculator import calculate_reward

    program = get_program("multiply")
    eval_set = generate_eval_set(program, num_evals=50)

    correct_code = """def solution(a, b):
    return a * b"""

    print(f"Testing program: {program.name}")
    print(f"Code:\n{correct_code}\n")

    result = calculate_reward(correct_code, eval_set, verbose=False)

    print(f"Results:")
    print(f"  Tests passed: {result['num_passed']}/{result['num_total']}")
    print(f"  Reward: {result['reward']:.2%}")
    print(f"  Success rate: {result['success_rate']:.2%}")
    print()


def example_4_test_incorrect_code():
    """Example 4: Test incorrect code to see failure modes."""
    print("="*80)
    print("Example 4: Test Incorrect Implementation")
    print("="*80)

    from programs import get_program
    from eval_sets import generate_eval_set
    from reward_calculator import calculate_reward

    program = get_program("max")
    eval_set = generate_eval_set(program, num_evals=20)

    # Intentionally wrong implementation
    wrong_code = """def solution(a, b):
    return a  # Always returns first argument"""

    print(f"Testing program: {program.name}")
    print(f"Code:\n{wrong_code}\n")

    result = calculate_reward(wrong_code, eval_set, verbose=False)

    print(f"Results:")
    print(f"  Tests passed: {result['num_passed']}/{result['num_total']}")
    print(f"  Reward: {result['reward']:.2%}")
    print(f"\nFirst 5 errors:")
    for error in result['errors'][:5]:
        print(f"  {error}")
    print()


def example_5_test_code_extraction():
    """Example 5: Test code extraction from various formats."""
    print("="*80)
    print("Example 5: Code Extraction from Model Responses")
    print("="*80)

    from reward_calculator import extract_code_from_response

    # Simulated model responses
    responses = [
        # Response with markdown code block
        """Sure! Here's the solution:

```python
def solution(a, b):
    return a + b
```

This function adds two numbers together.""",

        # Response without markdown
        """def solution(a, b):
    return a + b""",

        # Response with just ```
        """Here's my answer:
```
def solution(a, b):
    return a + b
```
""",
    ]

    for i, response in enumerate(responses):
        print(f"Response {i+1}:")
        print(response)
        print("\nExtracted code:")
        code = extract_code_from_response(response)
        print(code)
        print("\n" + "-"*40 + "\n")


def example_6_list_all_programs():
    """Example 6: List all available programs by level."""
    print("="*80)
    print("Example 6: All Available Programs")
    print("="*80)

    from programs import get_programs_by_level

    for level in [1, 2]:
        programs = get_programs_by_level(level)
        print(f"\nLevel {level} Programs ({len(programs)} total):")
        for prog in programs:
            print(f"  - {prog.name:20s} {prog.description}")
    print()


def example_7_save_and_load_eval_set():
    """Example 7: Save and load eval sets."""
    print("="*80)
    print("Example 7: Save and Load Evaluation Sets")
    print("="*80)

    from programs import get_program
    from eval_sets import generate_eval_set, save_eval_set, load_eval_set
    import os

    program = get_program("divide")
    eval_set = generate_eval_set(program, num_evals=30)

    # Save
    os.makedirs("temp_eval", exist_ok=True)
    filepath = "temp_eval/divide_test.json"
    save_eval_set(program, eval_set, filepath)
    print(f"Saved {len(eval_set)} test cases to {filepath}")

    # Load
    loaded_eval_set = load_eval_set(filepath)
    print(f"Loaded {len(loaded_eval_set)} test cases from {filepath}")

    # Verify they're the same
    print(f"First test case:")
    print(f"  Original: {eval_set[0]}")
    print(f"  Loaded:   {loaded_eval_set[0]}")
    print(f"  Match: {eval_set[0] == loaded_eval_set[0]}")

    # Show that JSON is human-readable
    print(f"\nJSON file is human-readable! First few lines:")
    with open(filepath, 'r') as f:
        lines = f.readlines()[:10]
        for line in lines:
            print(f"  {line.rstrip()}")

    # Cleanup
    os.remove(filepath)
    os.rmdir("temp_eval")
    print(f"\nCleaned up temporary files")
    print()


def main():
    """Run all examples."""
    examples = [
        example_1_inspect_program,
        example_2_generate_and_inspect_eval_set,
        example_3_test_correct_code,
        example_4_test_incorrect_code,
        example_5_test_code_extraction,
        example_6_list_all_programs,
        example_7_save_and_load_eval_set,
    ]

    print("\n" + "#"*80)
    print("# lm2code - Example Usage")
    print("#"*80 + "\n")

    for example in examples:
        example()
        input("Press Enter to continue to next example...")
        print("\n")

    print("="*80)
    print("All examples completed!")
    print("="*80)


if __name__ == "__main__":
    main()
