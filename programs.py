"""
Program definitions for lm2code.

Each program has:
- name: identifier
- description: what the program does
- level: difficulty level (1, 2, etc.)
- ground_truth: the actual implementation
- prompt_template: instruction given to the model
"""

from dataclasses import dataclass
from typing import Callable, List, Tuple, Any, Optional
import json
import os


@dataclass
class Program:
    """Definition of a program to be learned."""
    name: str
    description: str
    level: int
    ground_truth: str
    prompt_template: str

    def __post_init__(self):
        """Validate the program definition."""
        # Compile the ground truth to ensure it's valid Python
        try:
            compile(self.ground_truth, '<string>', 'exec')
        except SyntaxError as e:
            raise ValueError(f"Invalid ground_truth for {self.name}: {e}")

    def get_prompt_with_examples(self, num_examples: Optional[int] = None, eval_dir: str = "eval_sets") -> str:
        """
        Build prompt with dynamically loaded examples.

        Args:
            num_examples: Number of examples to include (10, 25, 50, or 100).
                         If None, uses the base prompt without examples.
            eval_dir: Directory containing curated example sets

        Returns:
            Prompt string with examples formatted as solution(inputs) -> output
        """
        if num_examples is None:
            return self.prompt_template

        # Load curated examples
        curated_path = os.path.join(eval_dir, f"{self.name}_curated_{num_examples}.json")

        # If exact match doesn't exist, find the closest available
        if not os.path.exists(curated_path):
            # Find available curated files
            available = []
            for f in os.listdir(eval_dir):
                if f.startswith(f"{self.name}_curated_") and f.endswith(".json"):
                    n = int(f.replace(f"{self.name}_curated_", "").replace(".json", ""))
                    available.append(n)

            if available:
                # Use the closest available number >= num_examples, or the largest if none are >=
                available.sort()
                closest = None
                for n in available:
                    if n >= num_examples:
                        closest = n
                        break
                if closest is None:
                    closest = available[-1]

                curated_path = os.path.join(eval_dir, f"{self.name}_curated_{closest}.json")
                print(f"Warning: Requested {num_examples} examples but using {closest} for {self.name}")
            else:
                raise FileNotFoundError(f"No curated examples found for {self.name}")

        with open(curated_path, 'r') as f:
            data = json.load(f)

        examples = data['examples'][:num_examples]  # Ensure we don't exceed requested amount

        # Format examples
        example_lines = []
        for ex in examples:
            inputs = ex['inputs']
            output = ex['expected_output']

            # Format the input args
            if len(inputs) == 1:
                input_arg = inputs[0]
                # Handle list inputs specially
                if isinstance(input_arg, list):
                    input_str = str(input_arg)
                else:
                    input_str = repr(input_arg) if isinstance(input_arg, str) else str(input_arg)
            else:
                # Multiple arguments
                input_str = ", ".join([repr(inp) if isinstance(inp, str) else str(inp) for inp in inputs])

            # Format output
            output_str = repr(output) if isinstance(output, str) else str(output)

            example_lines.append(f"solution({input_str}) -> {output_str}")

        # Build full prompt - remove the placeholder text completely
        base_prompt = self.prompt_template.replace("Examples will be loaded dynamically.", "").strip()
        prompt = base_prompt + "\n\nExamples:\n" + "\n".join(example_lines)

        return prompt


# Level 1: Simple Operations
LEVEL1_PROGRAMS = [
    Program(
        name="add",
        description="Add two numbers",
        level=1,
        ground_truth="""def solution(a, b):
    return a + b""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'a' and 'b'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="subtract",
        description="Subtract two numbers",
        level=1,
        ground_truth="""def solution(a, b):
    return a - b""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'a' and 'b'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="divide",
        description="Divide two numbers",
        level=1,
        ground_truth="""def solution(a, b):
    return a / b""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'a' and 'b'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="multiply",
        description="Multiply two numbers",
        level=1,
        ground_truth="""def solution(a, b):
    return a * b""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'a' and 'b'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="a_plus_2b",
        description="Compute a + 2*b",
        level=1,
        ground_truth="""def solution(a, b):
    return a + 2 * b""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'a' and 'b'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="a_mod_2",
        description="Compute a % 2",
        level=1,
        ground_truth="""def solution(a, b):
    return a % 2""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'a' and 'b'.

Examples will be loaded dynamically."""
    ),
]

# Level 2: Conditional Operations
LEVEL2_PROGRAMS = [
    Program(
        name="greater_than",
        description="Check if a > b",
        level=2,
        ground_truth="""def solution(a, b):
    return a > b""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'a' and 'b'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="less_than",
        description="Check if a < b",
        level=2,
        ground_truth="""def solution(a, b):
    return a < b""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'a' and 'b'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="spam_classifier",
        description="Simple conditional classifier",
        level=2,
        ground_truth="""def solution(a, b):
    if a > b:
        return "SPAM"
    else:
        return "NOT SPAM\"""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'a' and 'b'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="max",
        description="Return maximum of two numbers",
        level=2,
        ground_truth="""def solution(a, b):
    return max(a, b)""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'a' and 'b'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="min",
        description="Return minimum of two numbers",
        level=2,
        ground_truth="""def solution(a, b):
    return min(a, b)""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'a' and 'b'.

Examples will be loaded dynamically."""
    ),
]

# Level 3: List Operations
LEVEL3_PROGRAMS = [
    Program(
        name="sum_list",
        description="Sum all elements in a list",
        level=3,
        ground_truth="""def solution(lst):
    return sum(lst)""",
        prompt_template="""Write a Python function called 'solution' that takes one parameter 'lst'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="count_evens",
        description="Count even numbers in a list",
        level=3,
        ground_truth="""def solution(lst):
    return sum(1 for x in lst if x % 2 == 0)""",
        prompt_template="""Write a Python function called 'solution' that takes one parameter 'lst'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="max_of_list",
        description="Return maximum element in a list",
        level=3,
        ground_truth="""def solution(lst):
    return max(lst)""",
        prompt_template="""Write a Python function called 'solution' that takes one parameter 'lst'.

Examples will be loaded dynamically."""
    ),
]

# Level 4: Complex Decision Trees
LEVEL4_PROGRAMS = [
    Program(
        name="categorize_number",
        description="Categorize a number by magnitude and sign",
        level=4,
        ground_truth="""def solution(n):
    if n == 0:
        return "Q"
    elif n > 0:
        if n < 10:
            return "R1"
        elif n < 100:
            return "R2"
        else:
            return "R3"
    else:
        if n > -10:
            return "S1"
        elif n > -100:
            return "S2"
        else:
            return "S3\"""",
        prompt_template="""Write a Python function called 'solution' that takes one parameter 'n'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="grade_calculator",
        description="Calculate letter grade from score and attendance",
        level=4,
        ground_truth="""def solution(x, y):
    if y < 75:
        return "T1"
    elif x >= 90:
        return "T5"
    elif x >= 80:
        return "T4"
    elif x >= 70:
        return "T3"
    elif x >= 60:
        return "T2"
    else:
        return "T1\"""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'x' and 'y'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="fizzbuzz_single",
        description="Return Fizz, Buzz, FizzBuzz, or number",
        level=4,
        ground_truth="""def solution(n):
    if n % 15 == 0:
        return "Alpha"
    elif n % 3 == 0:
        return "Beta"
    elif n % 5 == 0:
        return "Gamma"
    else:
        return n""",
        prompt_template="""Write a Python function called 'solution' that takes one parameter 'n'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="rock_paper_scissors",
        description="Determine winner of rock-paper-scissors",
        level=4,
        ground_truth="""def solution(x, y):
    if x == y:
        return "Z"
    elif (x == "alpha" and y == "gamma") or (x == "gamma" and y == "beta") or (x == "beta" and y == "alpha"):
        return "X"
    else:
        return "Y\"""",
        prompt_template="""Write a Python function called 'solution' that takes two parameters 'x' and 'y'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="triangle_type",
        description="Classify triangle by side lengths",
        level=4,
        ground_truth="""def solution(x, y, z):
    if x <= 0 or y <= 0 or z <= 0:
        return "type_d"
    elif x + y <= z or x + z <= y or y + z <= x:
        return "type_d"
    elif x == y == z:
        return "type_a"
    elif x == y or y == z or x == z:
        return "type_b"
    else:
        return "type_c\"""",
        prompt_template="""Write a Python function called 'solution' that takes three parameters 'x', 'y', and 'z'.

Examples will be loaded dynamically."""
    ),
    Program(
        name="season_from_month",
        description="Return season name from month number",
        level=4,
        ground_truth="""def solution(n):
    if n in [12, 1, 2]:
        return "group_a"
    elif n in [3, 4, 5]:
        return "group_b"
    elif n in [6, 7, 8]:
        return "group_c"
    elif n in [9, 10, 11]:
        return "group_d"
    else:
        return "invalid\"""",
        prompt_template="""Write a Python function called 'solution' that takes one parameter 'n'.

Examples will be loaded dynamically."""
    ),
]

# All programs registry
ALL_PROGRAMS = {
    **{prog.name: prog for prog in LEVEL1_PROGRAMS},
    **{prog.name: prog for prog in LEVEL2_PROGRAMS},
    **{prog.name: prog for prog in LEVEL3_PROGRAMS},
    **{prog.name: prog for prog in LEVEL4_PROGRAMS},
}


def get_program(name: str) -> Program:
    """Get a program by name."""
    if name not in ALL_PROGRAMS:
        raise ValueError(f"Program '{name}' not found. Available: {list(ALL_PROGRAMS.keys())}")
    return ALL_PROGRAMS[name]


def get_programs_by_level(level: int) -> List[Program]:
    """Get all programs for a specific level."""
    return [prog for prog in ALL_PROGRAMS.values() if prog.level == level]
