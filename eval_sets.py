"""
Generate evaluation sets for each program.

Each eval set contains 100 test cases with diverse inputs
to comprehensively test the program.
"""

import random
import numpy as np
from typing import List, Tuple, Any
from programs import Program


def generate_eval_set(program: Program, num_evals: int = 100, seed: int = 42) -> List[Tuple[Tuple[Any, ...], Any]]:
    """
    Generate evaluation set for a program.

    Args:
        program: Program definition
        num_evals: Number of test cases to generate
        seed: Random seed for reproducibility

    Returns:
        List of (inputs, expected_output) tuples
    """
    random.seed(seed)
    np.random.seed(seed)

    # Compile and execute the ground truth
    namespace = {}
    exec(program.ground_truth, namespace)
    solution_func = namespace['solution']

    eval_set = []

    # Generate diverse test cases based on program level
    if program.level == 1:
        # Simple operations: test with various numeric inputs
        eval_set.extend(_generate_numeric_tests(solution_func, num_evals))
    elif program.level == 2:
        # Conditional operations: ensure coverage of both branches
        eval_set.extend(_generate_conditional_tests(solution_func, num_evals, program.name))
    elif program.level == 3:
        # List operations: test with various list inputs
        eval_set.extend(_generate_list_tests(solution_func, num_evals, program.name))
    elif program.level == 4:
        # Complex decision trees: test all branches
        eval_set.extend(_generate_decision_tree_tests(solution_func, num_evals, program.name))

    return eval_set[:num_evals]


def _generate_numeric_tests(func: callable, num_evals: int) -> List[Tuple[Tuple[Any, ...], Any]]:
    """Generate test cases for numeric operations."""
    tests = []

    # Categories of test cases
    # 1. Small positive integers
    for _ in range(num_evals // 5):
        a, b = random.randint(1, 100), random.randint(1, 100)
        tests.append(((a, b), func(a, b)))

    # 2. Small negative integers
    for _ in range(num_evals // 5):
        a, b = random.randint(-100, -1), random.randint(-100, -1)
        tests.append(((a, b), func(a, b)))

    # 3. Mixed positive and negative
    for _ in range(num_evals // 5):
        a = random.randint(-100, 100)
        b = random.randint(-100, 100)
        # Avoid division by zero - skip if b is 0 for division operations
        if b == 0:
            b = random.choice([-1, 1])
        tests.append(((a, b), func(a, b)))

    # 4. Floating point numbers
    for _ in range(num_evals // 5):
        a = random.uniform(-100, 100)
        b = random.uniform(-100, 100)
        # Avoid division by zero
        if abs(b) < 0.01:
            b = 1.0
        tests.append(((a, b), func(a, b)))

    # 5. Edge cases
    edge_cases = [
        (0, 1), (1, 1),
        (1, 1), (-1, -1), (-1, 1), (1, -1),
        (1000, 1), (1, 1000),
        (0.1, 0.2), (-0.1, -0.2),
        (100.5, 50.25), (-100.5, 50.25),
    ]
    for a, b in edge_cases:
        # Skip division by zero for all operations (simpler)
        if b == 0:
            continue
        tests.append(((a, b), func(a, b)))

    return tests


def _generate_conditional_tests(func: callable, num_evals: int, program_name: str) -> List[Tuple[Tuple[Any, ...], Any]]:
    """Generate test cases for conditional operations."""
    tests = []

    if program_name == "spam_classifier":
        # Ensure balanced coverage of both branches
        # Case 1: a > b (should return "SPAM")
        for _ in range(num_evals // 2):
            b = random.randint(-100, 100)
            a = random.randint(b + 1, b + 100)
            tests.append(((a, b), func(a, b)))

        # Case 2: a <= b (should return "NOT SPAM")
        for _ in range(num_evals // 2):
            a = random.randint(-100, 100)
            b = random.randint(a, a + 100)
            tests.append(((a, b), func(a, b)))

    elif program_name in ["greater_than", "less_than"]:
        # Boolean comparisons
        # Case 1: True cases
        for _ in range(num_evals // 3):
            if program_name == "greater_than":
                b = random.randint(-100, 100)
                a = random.randint(b + 1, b + 100)
            else:  # less_than
                a = random.randint(-100, 100)
                b = random.randint(a + 1, a + 100)
            tests.append(((a, b), func(a, b)))

        # Case 2: False cases
        for _ in range(num_evals // 3):
            if program_name == "greater_than":
                a = random.randint(-100, 100)
                b = random.randint(a, a + 100)
            else:  # less_than
                b = random.randint(-100, 100)
                a = random.randint(b, b + 100)
            tests.append(((a, b), func(a, b)))

        # Case 3: Edge cases (equal values)
        for _ in range(num_evals // 3):
            a = random.randint(-100, 100)
            b = a
            tests.append(((a, b), func(a, b)))

    elif program_name in ["max", "min"]:
        # Min/max operations
        # Case 1: a > b
        for _ in range(num_evals // 3):
            b = random.randint(-100, 100)
            a = random.randint(b + 1, b + 100)
            tests.append(((a, b), func(a, b)))

        # Case 2: a < b
        for _ in range(num_evals // 3):
            a = random.randint(-100, 100)
            b = random.randint(a + 1, a + 100)
            tests.append(((a, b), func(a, b)))

        # Case 3: a == b
        for _ in range(num_evals // 3):
            a = random.randint(-100, 100)
            b = a
            tests.append(((a, b), func(a, b)))

    return tests


def _generate_list_tests(func: callable, num_evals: int, program_name: str) -> List[Tuple[Tuple[Any, ...], Any]]:
    """Generate test cases for list operations."""
    tests = []

    if program_name == "sum_list":
        # Test with various list sizes and values
        # Small positive lists
        for _ in range(num_evals // 5):
            lst = [random.randint(1, 50) for _ in range(random.randint(1, 10))]
            tests.append(((lst,), func(lst)))

        # Lists with negative numbers
        for _ in range(num_evals // 5):
            lst = [random.randint(-50, 50) for _ in range(random.randint(1, 10))]
            tests.append(((lst,), func(lst)))

        # Single element lists
        for _ in range(num_evals // 5):
            lst = [random.randint(-100, 100)]
            tests.append(((lst,), func(lst)))

        # Larger lists
        for _ in range(num_evals // 5):
            lst = [random.randint(-20, 20) for _ in range(random.randint(10, 20))]
            tests.append(((lst,), func(lst)))

        # Edge cases
        edge_cases = [
            [],
            [0],
            [0, 0, 0],
            [1, -1, 2, -2],
            [100, 200, 300],
            [-100, -200, -300],
        ]
        for lst in edge_cases:
            tests.append(((lst,), func(lst)))

    elif program_name == "count_evens":
        # Lists with mix of even/odd
        for _ in range(num_evals // 4):
            lst = [random.randint(1, 100) for _ in range(random.randint(1, 15))]
            tests.append(((lst,), func(lst)))

        # All even lists
        for _ in range(num_evals // 4):
            lst = [random.randint(1, 50) * 2 for _ in range(random.randint(1, 10))]
            tests.append(((lst,), func(lst)))

        # All odd lists
        for _ in range(num_evals // 4):
            lst = [random.randint(0, 50) * 2 + 1 for _ in range(random.randint(1, 10))]
            tests.append(((lst,), func(lst)))

        # Edge cases
        edge_cases = [
            [],
            [0],
            [1],
            [2],
            [-2, -4, -6],
            [-1, -3, -5],
            [0, 1, 2, 3, 4, 5],
        ]
        for lst in edge_cases:
            tests.append(((lst,), func(lst)))

    elif program_name == "max_of_list":
        # Random lists (non-empty since max requires non-empty)
        for _ in range(num_evals // 4):
            lst = [random.randint(-100, 100) for _ in range(random.randint(1, 10))]
            tests.append(((lst,), func(lst)))

        # All positive
        for _ in range(num_evals // 4):
            lst = [random.randint(1, 100) for _ in range(random.randint(1, 10))]
            tests.append(((lst,), func(lst)))

        # All negative
        for _ in range(num_evals // 4):
            lst = [random.randint(-100, -1) for _ in range(random.randint(1, 10))]
            tests.append(((lst,), func(lst)))

        # Edge cases
        edge_cases = [
            [0],
            [1],
            [-1],
            [5, 5, 5],
            [1, 2, 3, 4, 5],
            [5, 4, 3, 2, 1],
            [-10, -5, -1],
            [100],
        ]
        for lst in edge_cases:
            tests.append(((lst,), func(lst)))

    return tests


def _generate_decision_tree_tests(func: callable, num_evals: int, program_name: str) -> List[Tuple[Tuple[Any, ...], Any]]:
    """Generate test cases for complex decision tree operations."""
    tests = []

    if program_name == "categorize_number":
        # Zero
        tests.append(((0,), func(0)))

        # Small positive (1-9)
        for _ in range(num_evals // 7):
            n = random.randint(1, 9)
            tests.append(((n,), func(n)))

        # Medium positive (10-99)
        for _ in range(num_evals // 7):
            n = random.randint(10, 99)
            tests.append(((n,), func(n)))

        # Large positive (100+)
        for _ in range(num_evals // 7):
            n = random.randint(100, 1000)
            tests.append(((n,), func(n)))

        # Small negative (-9 to -1)
        for _ in range(num_evals // 7):
            n = random.randint(-9, -1)
            tests.append(((n,), func(n)))

        # Medium negative (-99 to -10)
        for _ in range(num_evals // 7):
            n = random.randint(-99, -10)
            tests.append(((n,), func(n)))

        # Large negative (-1000 to -100)
        for _ in range(num_evals // 7):
            n = random.randint(-1000, -100)
            tests.append(((n,), func(n)))

        # Boundary cases
        boundary_cases = [0, 1, 9, 10, 99, 100, -1, -9, -10, -99, -100]
        for n in boundary_cases:
            tests.append(((n,), func(n)))

    elif program_name == "grade_calculator":
        # Low attendance (automatic F)
        for _ in range(num_evals // 6):
            score = random.randint(0, 100)
            attendance = random.randint(0, 74)
            tests.append(((score, attendance), func(score, attendance)))

        # A grades (90+, attendance >= 75)
        for _ in range(num_evals // 6):
            score = random.randint(90, 100)
            attendance = random.randint(75, 100)
            tests.append(((score, attendance), func(score, attendance)))

        # B grades (80-89)
        for _ in range(num_evals // 6):
            score = random.randint(80, 89)
            attendance = random.randint(75, 100)
            tests.append(((score, attendance), func(score, attendance)))

        # C grades (70-79)
        for _ in range(num_evals // 6):
            score = random.randint(70, 79)
            attendance = random.randint(75, 100)
            tests.append(((score, attendance), func(score, attendance)))

        # D grades (60-69)
        for _ in range(num_evals // 6):
            score = random.randint(60, 69)
            attendance = random.randint(75, 100)
            tests.append(((score, attendance), func(score, attendance)))

        # F grades (below 60, attendance ok)
        for _ in range(num_evals // 6):
            score = random.randint(0, 59)
            attendance = random.randint(75, 100)
            tests.append(((score, attendance), func(score, attendance)))

        # Boundary cases
        boundary_cases = [
            (90, 75), (89, 75), (80, 75), (79, 75), (70, 75), (69, 75), (60, 75), (59, 75),
            (100, 74), (95, 100), (0, 0), (50, 50),
        ]
        for score, attendance in boundary_cases:
            tests.append(((score, attendance), func(score, attendance)))

    elif program_name == "fizzbuzz_single":
        # FizzBuzz (divisible by 15)
        for _ in range(num_evals // 4):
            n = random.randint(1, 20) * 15
            tests.append(((n,), func(n)))

        # Fizz only (divisible by 3, not 5)
        fizz_candidates = [n for n in range(1, 200) if n % 3 == 0 and n % 5 != 0]
        for _ in range(num_evals // 4):
            n = random.choice(fizz_candidates)
            tests.append(((n,), func(n)))

        # Buzz only (divisible by 5, not 3)
        buzz_candidates = [n for n in range(1, 200) if n % 5 == 0 and n % 3 != 0]
        for _ in range(num_evals // 4):
            n = random.choice(buzz_candidates)
            tests.append(((n,), func(n)))

        # Neither (not divisible by 3 or 5)
        neither_candidates = [n for n in range(1, 200) if n % 3 != 0 and n % 5 != 0]
        for _ in range(num_evals // 4):
            n = random.choice(neither_candidates)
            tests.append(((n,), func(n)))

        # Specific cases
        specific_cases = [1, 2, 3, 4, 5, 6, 9, 10, 12, 15, 30, 45]
        for n in specific_cases:
            tests.append(((n,), func(n)))

    elif program_name == "rock_paper_scissors":
        choices = ["alpha", "beta", "gamma"]

        # All combinations (9 total, repeat for coverage)
        for _ in range(num_evals // 9 + 1):
            for p1 in choices:
                for p2 in choices:
                    tests.append(((p1, p2), func(p1, p2)))

        # Random combinations to fill remaining
        while len(tests) < num_evals:
            p1 = random.choice(choices)
            p2 = random.choice(choices)
            tests.append(((p1, p2), func(p1, p2)))

    elif program_name == "triangle_type":
        # Equilateral triangles
        for _ in range(num_evals // 5):
            side = random.randint(1, 100)
            tests.append(((side, side, side), func(side, side, side)))

        # Isosceles triangles
        for _ in range(num_evals // 5):
            equal_side = random.randint(2, 50)
            different_side = random.randint(1, equal_side * 2 - 1)  # valid triangle
            combo = random.choice([(equal_side, equal_side, different_side),
                                   (equal_side, different_side, equal_side),
                                   (different_side, equal_side, equal_side)])
            tests.append((combo, func(*combo)))

        # Scalene triangles (all different, valid)
        for _ in range(num_evals // 5):
            a = random.randint(3, 20)
            b = random.randint(3, 20)
            c = random.randint(abs(a - b) + 1, a + b - 1)
            if a != b and b != c and a != c:
                tests.append(((a, b, c), func(a, b, c)))

        # Invalid triangles (sum of two sides <= third)
        for _ in range(num_evals // 5):
            a = random.randint(1, 10)
            b = random.randint(1, 10)
            c = a + b + random.randint(0, 10)  # c >= a + b
            tests.append(((a, b, c), func(a, b, c)))

        # Invalid (negative or zero)
        invalid_cases = [
            (0, 5, 5), (-1, 5, 5), (5, 0, 5), (5, -1, 5),
            (0, 0, 0), (-5, -5, -5), (1, 2, 3), (1, 1, 5),
        ]
        for a, b, c in invalid_cases:
            tests.append(((a, b, c), func(a, b, c)))

        # Known valid triangles
        valid_cases = [
            (3, 4, 5), (5, 12, 13), (8, 15, 17),  # scalene
            (5, 5, 6), (10, 10, 12),  # isosceles
            (7, 7, 7), (10, 10, 10),  # equilateral
        ]
        for a, b, c in valid_cases:
            tests.append(((a, b, c), func(a, b, c)))

    elif program_name == "season_from_month":
        # Winter (12, 1, 2)
        for _ in range(num_evals // 5):
            month = random.choice([12, 1, 2])
            tests.append(((month,), func(month)))

        # Spring (3, 4, 5)
        for _ in range(num_evals // 5):
            month = random.choice([3, 4, 5])
            tests.append(((month,), func(month)))

        # Summer (6, 7, 8)
        for _ in range(num_evals // 5):
            month = random.choice([6, 7, 8])
            tests.append(((month,), func(month)))

        # Fall (9, 10, 11)
        for _ in range(num_evals // 5):
            month = random.choice([9, 10, 11])
            tests.append(((month,), func(month)))

        # Invalid months
        invalid_months = [0, -1, 13, 14, 100, -12]
        for month in invalid_months:
            tests.append(((month,), func(month)))

        # All valid months
        for month in range(1, 13):
            tests.append(((month,), func(month)))

    return tests


def save_eval_set(program: Program, eval_set: List[Tuple[Tuple[Any, ...], Any]], filepath: str):
    """Save eval set to a JSON file for readability."""
    import json

    # Convert eval set to JSON-serializable format
    json_eval_set = []
    for inputs, expected_output in eval_set:
        json_eval_set.append({
            'inputs': list(inputs),
            'expected_output': expected_output
        })

    data = {
        'program_name': program.name,
        'program_description': program.description,
        'level': program.level,
        'num_test_cases': len(eval_set),
        'test_cases': json_eval_set
    }

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_eval_set(filepath: str) -> List[Tuple[Tuple[Any, ...], Any]]:
    """Load eval set from a JSON file."""
    import json

    with open(filepath, 'r') as f:
        data = json.load(f)

    # Convert back to tuple format
    eval_set = []
    for test_case in data['test_cases']:
        inputs = tuple(test_case['inputs'])
        expected_output = test_case['expected_output']
        eval_set.append((inputs, expected_output))

    return eval_set


if __name__ == "__main__":
    # Generate eval sets for all programs
    from programs import ALL_PROGRAMS
    import os

    os.makedirs("eval_sets", exist_ok=True)

    for program_name, program in ALL_PROGRAMS.items():
        eval_set = generate_eval_set(program, num_evals=100)
        filepath = f"eval_sets/{program_name}_eval.json"
        save_eval_set(program, eval_set, filepath)
        print(f"Generated {len(eval_set)} test cases for {program_name}")
        print(f"  Saved to: {filepath}")

        # Print sample test cases
        print(f"  Sample test cases:")
        for i, (inputs, output) in enumerate(eval_set[:3]):
            print(f"    {i+1}. Input: {inputs}, Expected: {output}")
        print()
