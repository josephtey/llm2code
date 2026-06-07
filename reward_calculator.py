"""
Code execution and reward calculation system.

This module handles:
1. Extracting code from model outputs
2. Executing generated code safely
3. Running test cases
4. Computing rewards based on correctness
"""

import re
import sys
import io
import os
import traceback
from typing import List, Tuple, Any, Dict
import numpy as np
from contextlib import redirect_stdout, redirect_stderr
import signal
from multiprocessing import Process, Queue


class CodeExecutionError(Exception):
    """Raised when code execution fails."""
    pass


def extract_code_from_response(response: str) -> str:
    """
    Extract Python code from model response.

    Looks for code blocks marked with ```python or ```
    If no code block found, returns the entire response.
    """
    # Try to find code block with ```python
    pattern = r"```python\s*(.*?)```"
    matches = re.findall(pattern, response, re.DOTALL)
    if matches:
        return matches[0].strip()

    # Try to find code block with just ```
    pattern = r"```\s*(.*?)```"
    matches = re.findall(pattern, response, re.DOTALL)
    if matches:
        return matches[0].strip()

    # No code block found, return cleaned response
    # Remove common conversational prefixes
    cleaned = response.strip()
    for prefix in ["Here's", "Here is", "Sure", "Certainly"]:
        if cleaned.startswith(prefix):
            # Find the first line that starts with 'def'
            lines = cleaned.split('\n')
            for i, line in enumerate(lines):
                if line.strip().startswith('def'):
                    cleaned = '\n'.join(lines[i:])
                    break

    return cleaned.strip()


def _execute_code_worker(queue: Queue, code: str, test_input: Tuple[Any, ...]):
    """Worker function to execute code in a separate process."""
    try:
        # Suppress all STDOUT and STDERR output
        with open(os.devnull, 'w') as devnull:
            with redirect_stdout(devnull), redirect_stderr(devnull):
                namespace = {}
                exec(code, namespace)

                if 'solution' not in namespace:
                    queue.put(('error', "No 'solution' function found in generated code"))
                    return

                solution_func = namespace['solution']
                result = solution_func(*test_input)
                queue.put(('success', result))
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        queue.put(('error', error_msg))


class TimeoutException(Exception):
    """Exception raised when code execution times out."""
    pass


def execute_code(code: str, test_input: Tuple[Any, ...], timeout: int = 2) -> Tuple[bool, Any, str]:
    """
    Execute generated code with a test input using multiprocessing for timeout.

    This approach uses a separate process to execute the code, which is safer
    than using signals (which can interfere with PyTorch's multithreading).

    Args:
        code: Python code to execute
        test_input: Input tuple to pass to the solution function
        timeout: Maximum execution time in seconds (default: 2)

    Returns:
        (success, result, error_message)
    """
    # Use multiprocessing to execute code with timeout
    queue = Queue()
    process = Process(target=_execute_code_worker, args=(queue, code, test_input))

    try:
        process.start()
        process.join(timeout=timeout)

        if process.is_alive():
            # Process is still running - timeout occurred
            process.terminate()
            process.join(timeout=1)
            if process.is_alive():
                process.kill()  # Force kill if terminate didn't work
                process.join()
            return False, None, f"TimeoutError: Execution exceeded {timeout} seconds (likely infinite loop)"

        # Process completed - check the result
        if not queue.empty():
            status, result = queue.get()
            if status == 'success':
                return True, result, ""
            else:
                return False, None, result
        else:
            # Process completed but no result in queue (shouldn't happen)
            return False, None, "Execution completed but no result returned"

    except Exception as e:
        # Clean up process if still running
        if process.is_alive():
            process.terminate()
            process.join()
        error_msg = f"{type(e).__name__}: {str(e)}"
        return False, None, error_msg


def compare_outputs(predicted: Any, expected: Any, tolerance: float = 1e-6) -> bool:
    """
    Compare predicted and expected outputs.

    Handles numeric comparisons with tolerance for floating point.
    """
    # Handle None
    if predicted is None or expected is None:
        return predicted == expected

    # Handle numeric types
    if isinstance(expected, (int, float, np.number)) and isinstance(predicted, (int, float, np.number)):
        if isinstance(expected, float) or isinstance(predicted, float):
            return abs(float(predicted) - float(expected)) < tolerance
        else:
            return predicted == expected

    # Handle boolean
    if isinstance(expected, bool) and isinstance(predicted, bool):
        return predicted == expected

    # Handle strings
    if isinstance(expected, str) and isinstance(predicted, str):
        return predicted.strip() == expected.strip()

    # Default equality
    return predicted == expected


def calculate_reward(
    code: str,
    eval_set: List[Tuple[Tuple[Any, ...], Any]],
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Calculate reward for generated code based on eval set.

    Args:
        code: Generated Python code
        eval_set: List of (inputs, expected_output) tuples
        verbose: Print detailed results

    Returns:
        Dictionary containing:
        - reward: float in [0, 1] (fraction of test cases passed)
        - num_passed: number of test cases passed
        - num_total: total number of test cases
        - errors: list of error messages
        - passed_tests: list of booleans indicating which tests passed
    """
    num_total = len(eval_set)
    num_passed = 0
    errors = []
    passed_tests = []

    for i, (test_input, expected_output) in enumerate(eval_set):
        success, result, error_msg = execute_code(code, test_input)

        if not success:
            passed_tests.append(False)
            errors.append(f"Test {i+1}: {error_msg}")
            if verbose:
                print(f"Test {i+1} FAILED: {error_msg}")
                print(f"  Input: {test_input}")
            continue

        # Compare outputs
        if compare_outputs(result, expected_output):
            num_passed += 1
            passed_tests.append(True)
            if verbose:
                print(f"Test {i+1} PASSED")
        else:
            passed_tests.append(False)
            error_msg = f"Wrong output: expected {expected_output}, got {result}"
            errors.append(f"Test {i+1}: {error_msg}")
            if verbose:
                print(f"Test {i+1} FAILED: {error_msg}")
                print(f"  Input: {test_input}")

    reward = num_passed / num_total if num_total > 0 else 0.0

    return {
        'reward': reward,
        'num_passed': num_passed,
        'num_total': num_total,
        'errors': errors,
        'passed_tests': passed_tests,
        'success_rate': reward
    }


if __name__ == "__main__":
    # Test the reward calculator
    from programs import get_program
    from eval_sets import generate_eval_set

    # Test with a correct implementation
    program = get_program("add")
    eval_set = generate_eval_set(program, num_evals=10)

    correct_code = """def solution(a, b):
    return a + b"""

    print("Testing correct implementation:")
    result = calculate_reward(correct_code, eval_set, verbose=True)
    print(f"\nReward: {result['reward']}")
    print(f"Passed: {result['num_passed']}/{result['num_total']}")

    # Test with an incorrect implementation
    incorrect_code = """def solution(a, b):
    return a - b"""

    print("\n" + "="*50)
    print("Testing incorrect implementation:")
    result = calculate_reward(incorrect_code, eval_set, verbose=True)
    print(f"\nReward: {result['reward']}")
    print(f"Passed: {result['num_passed']}/{result['num_total']}")
