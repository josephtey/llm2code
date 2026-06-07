"""
Baseline sampler that generates multiple samples without RL training.

This module provides a baseline comparison by sampling from the model
multiple times with different prompts (varying num_examples), without
any GRPO training.
"""

import os
# Disable tokenizer parallelism to avoid fork-after-parallelism issues
# This must be set BEFORE importing transformers/tokenizers
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Any
import numpy as np
import wandb
from pathlib import Path
from datetime import datetime

from programs import Program
from eval_sets import load_eval_set
from reward_calculator import extract_code_from_response, calculate_reward


class BaselineSampler:
    """Baseline sampler for code generation without RL."""

    def __init__(
        self,
        program: Program,
        model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        cache_dir: str = "/large_storage/hsulab/joetey/model_cache",
        device: str = None,
    ):
        """
        Initialize baseline sampler.

        Args:
            program: Program to generate code for
            model_name: Model to use
            cache_dir: Directory for caching downloaded models
            device: Device to use (auto-detected if None)
        """
        self.program = program
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load model and tokenizer
        print(f"Loading model {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=cache_dir,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
            cache_dir=cache_dir,
        )

        # Load eval set
        eval_path = f"eval_sets/{program.name}_eval.json"
        self.eval_set = load_eval_set(eval_path)
        print(f"Loaded {len(self.eval_set)} test cases")

    def sample(
        self,
        num_examples: int,
        num_samples: int = 100,
        temperature: float = 0.9,
        max_new_tokens: int = 512,
        top_p: float = 0.95,
        log_dir: Path = None,
    ) -> List[Dict[str, Any]]:
        """
        Sample multiple programs from the model.

        Args:
            num_examples: Number of examples in the prompt (10, 25, 50, or 100)
            num_samples: Number of samples to generate
            temperature: Sampling temperature (higher = more diverse)
            max_new_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            log_dir: Directory to save individual sample logs

        Returns:
            List of dicts with 'code', 'reward', 'shaped_reward', etc.
        """
        print(f"\nSampling {num_samples} programs with {num_examples} examples...")

        # Get prompt with examples
        prompt = self.program.get_prompt_with_examples(num_examples)

        # Log the prompt to wandb
        wandb.log({
            f"baseline/n{num_examples}/prompt": wandb.Html(f"<pre>{prompt}</pre>")
        })

        # Save prompt to file if log_dir is provided
        if log_dir is not None:
            prompt_file = log_dir / "prompt.txt"
            with open(prompt_file, 'w') as f:
                f.write(prompt)
            print(f"Prompt saved to {prompt_file}")

        results = []

        for i in range(num_samples):
            # Generate code
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                )

            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            try:
                # Extract code and compute reward
                code = extract_code_from_response(generated_text)
                result = calculate_reward(code, self.eval_set, verbose=False)

                reward = result['reward']
                # Apply same reward shaping as training (baseline=0, scale=1)
                shaped_reward = reward * 1.0

                # Print reward as we generate
                print(f"Sample {i + 1}/{num_samples}: Reward {reward:.4f} ({result['num_passed']}/{result['num_total']} tests passed)")

                # Log individual sample to wandb
                wandb.log({
                    f"baseline/n{num_examples}/reward": reward,
                    f"baseline/n{num_examples}/pass_rate": result['num_passed'] / result['num_total'],
                    f"baseline/n{num_examples}/sample_idx": i,
                })

                # Save individual sample to file
                if log_dir is not None:
                    sample_file = log_dir / f"sample_{i:04d}.txt"
                    with open(sample_file, 'w') as f:
                        f.write(f"{'='*80}\n")
                        f.write(f"Sample {i + 1}\n")
                        f.write(f"{'='*80}\n\n")
                        f.write(f"Reward: {reward:.4f}\n")
                        f.write(f"Passed: {result['num_passed']}/{result['num_total']} tests\n")
                        f.write(f"Pass Rate: {result['num_passed'] / result['num_total']:.2%}\n")
                        f.write(f"\n{'='*80}\n")
                        f.write(f"Generated Code:\n")
                        f.write(f"{'='*80}\n\n")
                        f.write(f"{code}\n")
                        if result['errors']:
                            f.write(f"\n{'='*80}\n")
                            f.write(f"Errors (first 3):\n")
                            f.write(f"{'='*80}\n")
                            for error in result['errors'][:3]:
                                f.write(f"  - {error}\n")

                results.append({
                    'sample_idx': i,
                    'code': code,
                    'reward': reward,
                    'shaped_reward': shaped_reward,
                    'num_passed': result['num_passed'],
                    'num_total': result['num_total'],
                    'errors': result['errors'][:3] if result['errors'] else [],
                })
            except Exception as e:
                # If extraction or evaluation fails, record error
                print(f"Sample {i + 1}/{num_samples}: ERROR - {type(e).__name__}")

                # Log error to wandb
                wandb.log({
                    f"baseline/n{num_examples}/reward": 0.0,
                    f"baseline/n{num_examples}/pass_rate": 0.0,
                    f"baseline/n{num_examples}/sample_idx": i,
                })

                # Save error to file
                if log_dir is not None:
                    sample_file = log_dir / f"sample_{i:04d}.txt"
                    with open(sample_file, 'w') as f:
                        f.write(f"{'='*80}\n")
                        f.write(f"Sample {i + 1}\n")
                        f.write(f"{'='*80}\n\n")
                        f.write(f"Reward: 0.0000\n")
                        f.write(f"ERROR: {type(e).__name__}: {str(e)}\n")
                        f.write(f"\n{'='*80}\n")
                        f.write(f"Raw Response (first 500 chars):\n")
                        f.write(f"{'='*80}\n\n")
                        f.write(f"{generated_text[:500]}...\n")

                results.append({
                    'sample_idx': i,
                    'code': None,
                    'reward': 0.0,
                    'shaped_reward': 0.0,
                    'num_passed': 0,
                    'num_total': len(self.eval_set),
                    'errors': [str(e)],
                })

        # Print summary statistics
        rewards = [r['shaped_reward'] for r in results]
        print(f"\nSummary for n_examples={num_examples}:")
        print(f"  Mean reward: {np.mean(rewards):.4f}")
        print(f"  Std reward:  {np.std(rewards):.4f}")
        print(f"  Max reward:  {np.max(rewards):.4f}")
        print(f"  Min reward:  {np.min(rewards):.4f}")

        return results


def run_baseline(
    program_name: str,
    num_samples: int = 100,
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    cache_dir: str = "/large_storage/hsulab/joetey/model_cache",
):
    """
    Run baseline sampling for all n_examples configurations.

    Args:
        program_name: Name of the program
        num_samples: Number of samples per configuration
        model_name: Model to use
        cache_dir: Cache directory for models
    """
    from programs import get_program

    program = get_program(program_name)

    # Initialize wandb
    wandb.init(
        project="lm2code",
        tags=[program_name, "baseline", f"level_{program.level}"],
        config={
            "mode": "baseline",
            "program_name": program_name,
            "program_level": program.level,
            "num_samples": num_samples,
            "model_name": model_name,
        },
        name=f"baseline_{program_name}",
    )

    # Create baseline sampler
    sampler = BaselineSampler(
        program=program,
        model_name=model_name,
        cache_dir=cache_dir,
    )

    # Create base logs directory
    base_logs_dir = Path("baseline_training_logs") / program_name
    base_logs_dir.mkdir(parents=True, exist_ok=True)

    # Run for each n_examples configuration
    all_results = {}

    for n_examples in [10, 25, 50, 100]:
        print(f"\n{'='*80}")
        print(f"Running baseline with n_examples={n_examples}")
        print(f"{'='*80}")

        # Create directory for this n_examples configuration
        n_logs_dir = base_logs_dir / f"n{n_examples}"
        n_logs_dir.mkdir(parents=True, exist_ok=True)

        results = sampler.sample(
            num_examples=n_examples,
            num_samples=num_samples,
            temperature=0.9,  # Higher temperature for diversity
            log_dir=n_logs_dir,
        )

        all_results[n_examples] = results

        # Log to wandb - plot shaped rewards
        shaped_rewards = [r['shaped_reward'] for r in results]

        # Log individual rewards as a histogram
        wandb.log({
            f"baseline/n{n_examples}/mean_reward": np.mean(shaped_rewards),
            f"baseline/n{n_examples}/std_reward": np.std(shaped_rewards),
            f"baseline/n{n_examples}/max_reward": np.max(shaped_rewards),
            f"baseline/n{n_examples}/min_reward": np.min(shaped_rewards),
        })

        # Log histogram of rewards
        wandb.log({
            f"baseline/n{n_examples}/reward_histogram": wandb.Histogram(shaped_rewards)
        })

        # Save summary to file
        summary_file = n_logs_dir / "summary.txt"
        with open(summary_file, 'w') as f:
            f.write(f"{'='*80}\n")
            f.write(f"Baseline Results - {program_name} - n_examples={n_examples}\n")
            f.write(f"{'='*80}\n\n")
            f.write(f"Summary Statistics:\n")
            f.write(f"  Mean Reward: {np.mean(shaped_rewards):.4f}\n")
            f.write(f"  Std Reward:  {np.std(shaped_rewards):.4f}\n")
            f.write(f"  Max Reward:  {np.max(shaped_rewards):.4f}\n")
            f.write(f"  Min Reward:  {np.min(shaped_rewards):.4f}\n")
            f.write(f"  Num Samples: {len(shaped_rewards)}\n")

        print(f"Summary saved to {summary_file}")
        print(f"Individual samples saved to {n_logs_dir}/sample_*.txt")

    wandb.finish()

    print(f"\n{'='*80}")
    print(f"Baseline completed for {program_name}!")
    print(f"Results saved to: {base_logs_dir}")
    print(f"  Structure: baseline_training_logs/{program_name}/n{{10,25,50,100}}/")
    print(f"    - prompt.txt: The prompt used")
    print(f"    - sample_XXXX.txt: Individual samples with rewards")
    print(f"    - summary.txt: Summary statistics")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run baseline sampling")
    parser.add_argument("--program", type=str, required=True, help="Program name")
    parser.add_argument("--num-samples", type=int, default=100, help="Number of samples per config")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct", help="Model to use")
    parser.add_argument("--cache-dir", type=str, default="/large_storage/hsulab/joetey/model_cache", help="Cache directory")

    args = parser.parse_args()

    run_baseline(
        program_name=args.program,
        num_samples=args.num_samples,
        model_name=args.model,
        cache_dir=args.cache_dir,
    )
