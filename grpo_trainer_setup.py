"""
GRPO Trainer setup for code generation RL.

This module sets up the GRPO (Group Relative Policy Optimization) trainer
from the TRL library to train language models to generate code.
"""

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoConfig,
    TrainingArguments,
)
from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig, get_peft_model
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
import os
from pathlib import Path
from datetime import datetime
import wandb
from concurrent.futures import ProcessPoolExecutor, as_completed

from programs import Program
from eval_sets import generate_eval_set, load_eval_set
from reward_calculator import extract_code_from_response, calculate_reward


@dataclass
class GRPOTrainingConfig:
    """Configuration for GRPO training."""
    # Model configuration
    # Default models (choose based on your hardware):
    # - "Qwen/Qwen2.5-Coder-1.5B-Instruct" (smaller, faster)
    # - "Qwen/Qwen2.5-Coder-7B-Instruct" (larger, better quality)
    # - "deepseek-ai/deepseek-coder-1.3b-instruct" (alternative)
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

    # Training hyperparameters
    learning_rate: float = 1e-4
    batch_size: int = 1  # Number of prompts per batch
    mini_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    num_train_epochs: int = 2  # Reduced from 10 for faster training
    max_steps: int = -1  # -1 means train for num_train_epochs

    # GRPO specific
    num_generations: int = 8  # Number of samples per prompt for GRPO (total samples = batch_size * num_generations)
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9

    # Optimization
    warmup_steps: int = 2
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Logging and saving
    logging_steps: int = 1
    save_steps: int = 100
    output_dir: str = "lm2code"

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Reward shaping
    reward_scale: float = 1.0
    reward_baseline: float = 0.0

    # LoRA configuration
    use_lora: bool = True  # Enabled LoRA for full model training
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: str = "all-linear"  # or specific modules like ["q_proj", "v_proj"]

    # Model cache directory (for storing downloaded models)
    cache_dir: str = "./model_cache/"


class CodeGenerationGRPOTrainer:
    """GRPO trainer for code generation tasks."""

    def __init__(
        self,
        program: Program,
        config: GRPOTrainingConfig,
        eval_set: Optional[List] = None,
        num_examples: Optional[int] = None,
    ):
        """
        Initialize GRPO trainer.

        Args:
            program: Program to train on
            config: Training configuration
            eval_set: Evaluation set (generated if not provided)
            num_examples: Number of examples to include in prompt (10, 25, 50, or 100)
        """
        self.program = program
        self.config = config
        self.num_examples = num_examples
        self.training_step = 0  # Track training steps for logging

        # Initialize wandb with project name and program-specific config
        wandb.init(
            project="lm2code",
            tags=[program.name, f"level_{program.level}"],
            config={
                "program_name": program.name,
                "program_level": program.level,
                "program_description": program.description,
                "model_name": config.model_name,
                "learning_rate": config.learning_rate,
                "batch_size": config.batch_size,
                "num_generations": config.num_generations,
                "num_train_epochs": config.num_train_epochs,
                "temperature": config.temperature,
                "max_new_tokens": config.max_new_tokens,
            },
            reinit=True,  # Allow reinitializing for multiple runs
        )

        # Create training_logs directory for saving generated programs
        self.training_logs_dir = Path("training_logs") / program.name / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.training_logs_dir.mkdir(parents=True, exist_ok=True)
        print(f"Training logs will be saved to: {self.training_logs_dir}")

        # Generate or load eval set
        if eval_set is None:
            print(f"Generating evaluation set for {program.name}...")
            self.eval_set = generate_eval_set(program, num_evals=100)
        else:
            self.eval_set = eval_set

        print(f"Loaded {len(self.eval_set)} test cases")

        # Load model and tokenizer
        print(f"Loading model {config.model_name}...")
        print(f"Using cache directory: {config.cache_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name,
            trust_remote_code=True,
            cache_dir=config.cache_dir,
        )

        # Set padding token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Load model with quantization config handling
        model_kwargs = {
            "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            "device_map": "auto" if torch.cuda.is_available() else None,
            "trust_remote_code": True,
            "cache_dir": config.cache_dir,
        }

        # Skip FP8 quantization if not supported
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                config.model_name,
                **model_kwargs,
            )
        except ValueError as e:
            if "fp8" in str(e).lower():
                print(f"Warning: FP8 quantization not supported, loading without quantization...")
                model_kwargs["quantization_config"] = None
                # Try to force load without quantization
                from transformers import AutoConfig
                model_config = AutoConfig.from_pretrained(
                    config.model_name,
                    trust_remote_code=True,
                    cache_dir=config.cache_dir,
                )
                model_config.quantization_config = None

                self.model = AutoModelForCausalLM.from_pretrained(
                    config.model_name,
                    config=model_config,
                    **model_kwargs,
                )
            else:
                raise

        # Prepare model for training
        self.model.config.use_cache = False

        # Apply LoRA if enabled
        if config.use_lora:
            print("Applying LoRA configuration...")
            lora_config = LoraConfig(
                task_type="CAUSAL_LM",
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=config.lora_target_modules,
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
            print("LoRA adapters applied successfully")

        # Create GRPO config
        self.grpo_config = GRPOConfig(
            output_dir=config.output_dir,
            num_train_epochs=config.num_train_epochs,
            per_device_train_batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate,
            warmup_steps=config.warmup_steps,
            logging_steps=config.logging_steps,
            save_steps=config.save_steps,
            max_grad_norm=config.max_grad_norm,
            weight_decay=config.weight_decay,
            bf16=torch.cuda.is_available(),
            remove_unused_columns=False,
            num_generations=config.num_generations,
            max_completion_length=config.max_new_tokens,
            temperature=config.temperature,
            report_to=["wandb"],
        )

        # Initialize trainer
        self.trainer = None
        self._setup_trainer()

    def _setup_trainer(self):
        """Set up the GRPO trainer."""

        # Create training dataset - just the prompts
        train_dataset = self._create_dataset()

        # Initialize GRPO trainer
        self.trainer = GRPOTrainer(
            model=self.model,
            args=self.grpo_config,
            train_dataset=train_dataset,
            processing_class=self.tokenizer,
            reward_funcs=self._reward_function,
        )

    def _create_dataset(self) -> List[Dict[str, str]]:
        """
        Create dataset for training.

        For GRPO, we just need prompts. The model will generate multiple
        completions per prompt, and rewards will be computed.
        """
        # For now, we use the same prompt repeatedly
        # In a more advanced setup, you might vary the prompt
        dataset = []

        # Create multiple training examples (can be the same prompt)
        num_train_examples = 100  # Number of training iterations (reduced for faster training)

        # Get prompt with dynamically loaded examples
        prompt = self.program.get_prompt_with_examples(self.num_examples)

        # Log the prompt to wandb
        try:
            wandb.log({
                "training/prompt": wandb.Html(f"<pre>{prompt}</pre>"),
                "training/num_examples": self.num_examples if self.num_examples else 0,
            })
        except Exception as e:
            # If wandb logging fails, just continue
            print(f"Warning: Could not log prompt to wandb: {e}")

        # Save prompt to training_logs directory
        prompt_file = self.training_logs_dir / "prompt.txt"
        with open(prompt_file, 'w') as f:
            f.write(prompt)
        print(f"Prompt saved to: {prompt_file}")

        for _ in range(num_train_examples):
            dataset.append({
                "prompt": prompt,
            })

        return dataset

    @staticmethod
    def _process_single_completion(
        idx: int,
        sample: str,
        eval_set: List,
        reward_baseline: float,
        reward_scale: float,
    ) -> Tuple[int, float, str, Dict[str, Any]]:
        """
        Process a single completion and calculate its reward.

        This method is static to enable parallel processing via multiprocessing.

        Args:
            idx: Index of the sample
            sample: Generated code completion
            eval_set: Evaluation test cases
            reward_baseline: Baseline reward for shaping
            reward_scale: Scale factor for reward shaping

        Returns:
            Tuple of (idx, shaped_reward, log_entry, result_dict)
        """
        try:
            # Extract code from response
            code = extract_code_from_response(sample)

            # Calculate reward based on test cases
            result = calculate_reward(code, eval_set, verbose=False)
            reward = result['reward']

            # Apply reward shaping
            shaped_reward = (reward - reward_baseline) * reward_scale

            # Prepare log entry for this sample
            log_entry = f"""{'='*80}
SAMPLE {idx + 1}
{'='*80}
Reward: {reward:.4f} ({result['num_passed']}/{result['num_total']} tests passed)
Shaped Reward: {shaped_reward:.4f}

Generated Code:
{'-'*80}
{code}
{'-'*80}

"""
            if result['num_passed'] < result['num_total']:
                log_entry += f"Errors (first 3):\n"
                for error in result['errors'][:3]:
                    log_entry += f"  - {error}\n"
                log_entry += "\n"

            return idx, shaped_reward, log_entry, result

        except Exception as e:
            # If anything goes wrong, assign zero reward
            shaped_reward = 0.0

            # Log error
            log_entry = f"""{'='*80}
SAMPLE {idx + 1}
{'='*80}
ERROR: {type(e).__name__}: {str(e)}
Reward: 0.0000

Raw Response:
{'-'*80}
{sample[:500]}...
{'-'*80}

"""
            result = {
                'reward': 0.0,
                'num_passed': 0,
                'num_total': len(eval_set),
                'error_type': type(e).__name__
            }

            return idx, shaped_reward, log_entry, result

    def _reward_function(self, prompts: List[str], completions: List[str], **kwargs) -> List[float]:
        """
        Compute rewards for generated samples in parallel.

        This function is called by GRPOTrainer to evaluate generations.

        Args:
            prompts: List of prompts (not used in our case)
            completions: List of generated code completions

        Returns:
            List of rewards (one per sample)
        """
        self.training_step += 1
        print(f"\n[Step {self.training_step}] Processing {len(completions)} completions in parallel...")

        # Create log file for this training step
        log_file_path = self.training_logs_dir / f"step_{self.training_step:04d}.txt"

        # Process completions in parallel
        num_workers = min(len(completions), os.cpu_count() or 1)

        # Initialize results storage (maintain order)
        results_data = [None] * len(completions)

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks
            future_to_idx = {
                executor.submit(
                    self._process_single_completion,
                    idx,
                    sample,
                    self.eval_set,
                    self.config.reward_baseline,
                    self.config.reward_scale,
                ): idx
                for idx, sample in enumerate(completions)
            }

            # Collect results as they complete
            for future in as_completed(future_to_idx):
                idx, shaped_reward, log_entry, result = future.result()
                results_data[idx] = (shaped_reward, log_entry, result)

                # Print progress
                if 'error_type' in result:
                    print(f"Sample {idx + 1}/{len(completions)}: ERROR - {result['error_type']}")
                else:
                    print(f"Sample {idx + 1}/{len(completions)}: Reward {result['reward']:.4f} ({result['num_passed']}/{result['num_total']} tests)")

        # Extract rewards and log entries in original order
        rewards = [data[0] for data in results_data]
        log_entries = [data[1] for data in results_data]

        # Print summary statistics for this batch
        print(f"Batch Summary: Mean={np.mean(rewards):.4f}, Max={np.max(rewards):.4f}, Min={np.min(rewards):.4f}, Std={np.std(rewards):.4f}")

        # Write all log entries to file
        with open(log_file_path, 'w') as f:
            f.write(f"{'='*80}\n")
            f.write(f"Training Step {self.training_step}\n")
            f.write(f"Program: {self.program.name}\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*80}\n")
            f.write(f"BATCH SUMMARY\n")
            f.write(f"{'='*80}\n")
            f.write(f"Mean Reward: {np.mean(rewards):.4f}\n")
            f.write(f"Max Reward:  {np.max(rewards):.4f}\n")
            f.write(f"Min Reward:  {np.min(rewards):.4f}\n")
            f.write(f"Std Reward:  {np.std(rewards):.4f}\n")
            f.write(f"{'='*80}\n")
            f.write(f"\n")
            f.write("".join(log_entries))

        # Log batch statistics to wandb
        try:
            import wandb
            wandb.log({
                "batch/mean_reward": np.mean(rewards),
                "batch/max_reward": np.max(rewards),
                "batch/min_reward": np.min(rewards),
                "batch/std_reward": np.std(rewards),
                "batch/training_step": self.training_step,
            })
        except Exception as e:
            # If wandb is not initialized or there's an error, just continue
            pass

        return rewards

    def train(self):
        """Start training."""
        print(f"\nStarting GRPO training for program: {self.program.name}")
        print(f"Level: {self.program.level}")
        print(f"Description: {self.program.description}")
        print(f"Number of test cases: {len(self.eval_set)}")
        print("="*80)

        self.trainer.train()

        print("\nTraining completed!")

    def save_model(self, path: str):
        """Save the trained model."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"Model saved to {path}")

    def evaluate(self, num_samples: int = 10, save_to_log: bool = False, log_prefix: str = "eval") -> Dict[str, Any]:
        """
        Evaluate the current model.

        Args:
            num_samples: Number of code samples to generate
            save_to_log: Whether to save evaluation to training_logs
            log_prefix: Prefix for log file (e.g., "before_training", "after_training")

        Returns:
            Evaluation metrics
        """
        print(f"\nEvaluating model on {self.program.name}...")

        # Get prompt with examples
        prompt = self.program.get_prompt_with_examples(self.num_examples)

        # Generate all samples
        print(f"Generating {num_samples} samples...")
        generated_texts = []
        for i in range(num_samples):
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
            ).to(self.config.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    do_sample=True,
                )

            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            generated_texts.append(generated_text)

        # Process all completions in parallel (reuse _process_single_completion)
        print(f"Evaluating {num_samples} samples in parallel...")
        num_workers = min(num_samples, os.cpu_count() or 1)
        results_data = [None] * num_samples

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            future_to_idx = {
                executor.submit(
                    self._process_single_completion,
                    idx,
                    generated_text,
                    self.eval_set,
                    0.0,  # No reward baseline for evaluation
                    1.0,  # No reward scaling for evaluation
                ): idx
                for idx, generated_text in enumerate(generated_texts)
            }

            for future in as_completed(future_to_idx):
                idx, reward, log_entry, result = future.result()
                results_data[idx] = (reward, log_entry, result)

        # Extract results in original order
        rewards = []
        eval_entries = []
        pass_rates = []

        for i, (reward, log_entry, result) in enumerate(results_data):
            rewards.append(reward)
            eval_entries.append(log_entry)
            pass_rates.append(result['num_passed'] / result['num_total'])

            # Print first 3 samples
            if i < 3:
                code = extract_code_from_response(generated_texts[i])
                print(f"\nSample {i+1}:")
                print(f"Generated code:\n{code}")
                print(f"Pass rate: {result['num_passed']}/{result['num_total']} ({result['reward']:.2%})")

        metrics = {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'max_reward': np.max(rewards),
            'min_reward': np.min(rewards),
            'mean_pass_rate': np.mean(pass_rates),
        }

        print(f"\nEvaluation Results:")
        print(f"  Mean Reward: {metrics['mean_reward']:.4f} ± {metrics['std_reward']:.4f}")
        print(f"  Max Reward: {metrics['max_reward']:.4f}")
        print(f"  Mean Pass Rate: {metrics['mean_pass_rate']:.2%}")

        # Save to log file if requested
        if save_to_log:
            log_file_path = self.training_logs_dir / f"{log_prefix}.txt"
            with open(log_file_path, 'w') as f:
                f.write(f"{'='*80}\n")
                f.write(f"Evaluation: {log_prefix.replace('_', ' ').title()}\n")
                f.write(f"Program: {self.program.name}\n")
                f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"{'='*80}\n")
                f.write(f"EVALUATION SUMMARY\n")
                f.write(f"{'='*80}\n")
                f.write(f"Mean Reward: {metrics['mean_reward']:.4f}\n")
                f.write(f"Max Reward:  {metrics['max_reward']:.4f}\n")
                f.write(f"Min Reward:  {metrics['min_reward']:.4f}\n")
                f.write(f"Std Reward:  {metrics['std_reward']:.4f}\n")
                f.write(f"Mean Pass Rate: {metrics['mean_pass_rate']:.2%}\n")
                f.write(f"{'='*80}\n")
                f.write(f"\n")
                f.write("".join(eval_entries))
            print(f"Evaluation saved to: {log_file_path}")

        return metrics


def create_trainer(
    program_name: str,
    config: Optional[GRPOTrainingConfig] = None,
    num_examples: Optional[int] = None,
) -> CodeGenerationGRPOTrainer:
    """
    Factory function to create a GRPO trainer.

    Args:
        program_name: Name of the program to train on
        config: Training configuration (uses defaults if not provided)
        num_examples: Number of examples to include in prompt (10, 25, 50, or 100)

    Returns:
        Configured GRPO trainer
    """
    from programs import get_program

    program = get_program(program_name)

    if config is None:
        config = GRPOTrainingConfig()

    trainer = CodeGenerationGRPOTrainer(program, config, num_examples=num_examples)

    return trainer
