"""
Main training script for GRPO code generation.

Usage:
    python train_grpo.py --program add
    python train_grpo.py --program subtract --epochs 20
    python train_grpo.py --level 1  # Train on all level 1 programs
"""

import os
# Disable tokenizer parallelism to avoid fork-after-parallelism issues
# This must be set BEFORE importing transformers/tokenizers
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
from typing import Optional

from programs import get_program, get_programs_by_level, ALL_PROGRAMS
from grpo_trainer_setup import GRPOTrainingConfig, create_trainer
from eval_sets import generate_eval_set, save_eval_set


def train_single_program(
    program_name: str,
    config: Optional[GRPOTrainingConfig] = None,
    generate_evals: bool = False,
    num_examples: Optional[int] = None,
):
    """
    Train on a single program.

    Args:
        program_name: Name of the program to train on
        config: Training configuration
        generate_evals: Whether to generate eval sets
        num_examples: Number of examples in prompt (10, 25, 50, or 100)
    """
    print(f"\n{'='*80}")
    print(f"Training on program: {program_name}")
    if num_examples is not None:
        print(f"Using {num_examples} examples in prompt")
    print(f"{'='*80}\n")

    # Get program
    program = get_program(program_name)

    # Generate eval set if needed
    if generate_evals:
        print("Generating evaluation set...")
        os.makedirs("eval_sets", exist_ok=True)
        eval_set = generate_eval_set(program, num_evals=100)
        save_eval_set(program, eval_set, f"eval_sets/{program_name}_eval.json")
        print(f"Saved eval set to eval_sets/{program_name}_eval.json")
    else:
        eval_set = None

    # Create config if not provided
    if config is None:
        config = GRPOTrainingConfig()
        config.output_dir = f"./grpo_checkpoints/{program_name}"

    # Create trainer
    trainer = create_trainer(program_name, config, num_examples=num_examples)

    # Evaluate before training
    print("\n" + "="*80)
    print("BEFORE TRAINING")
    print("="*80)
    trainer.evaluate(num_samples=5, save_to_log=True, log_prefix="before_training")

    # Train
    trainer.train()

    # Evaluate after training
    print("\n" + "="*80)
    print("AFTER TRAINING")
    print("="*80)
    trainer.evaluate(num_samples=10, save_to_log=True, log_prefix="after_training")

    # Save model
    model_path = f"./trained_models/{program_name}"
    os.makedirs(model_path, exist_ok=True)
    trainer.save_model(model_path)

    print(f"\n{'='*80}")
    print(f"Training completed for {program_name}!")
    print(f"Model saved to: {model_path}")
    print(f"{'='*80}\n")


def train_level(
    level: int,
    config: Optional[GRPOTrainingConfig] = None,
    generate_evals: bool = True,
    num_examples: Optional[int] = None,
):
    """
    Train on all programs in a level.

    Args:
        level: Level number (1, 2, etc.)
        config: Training configuration
        generate_evals: Whether to generate eval sets
        num_examples: Number of examples in prompt (10, 25, 50, or 100)
    """
    programs = get_programs_by_level(level)

    if not programs:
        print(f"No programs found for level {level}")
        return

    print(f"\nFound {len(programs)} programs for level {level}:")
    for prog in programs:
        print(f"  - {prog.name}: {prog.description}")

    for i, program in enumerate(programs):
        print(f"\n{'#'*80}")
        print(f"# Training {i+1}/{len(programs)}")
        print(f"{'#'*80}")

        # Create separate config for each program
        prog_config = config or GRPOTrainingConfig()
        prog_config.output_dir = f"./grpo_checkpoints/level{level}/{program.name}"

        train_single_program(program.name, prog_config, generate_evals, num_examples)


def main():
    parser = argparse.ArgumentParser(
        description="Train language model to generate code using GRPO"
    )

    # What to train on
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--program",
        type=str,
        help=f"Program name to train on. Available: {', '.join(ALL_PROGRAMS.keys())}"
    )
    group.add_argument(
        "--level",
        type=int,
        help="Train on all programs in a level (1, 2, etc.)"
    )

    # Training configuration
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        help="Model to use for training"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Training batch size (number of prompts per batch)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--num-generations",
        type=int,
        default=8,
        help="Number of samples per prompt for GRPO (total samples = batch_size * num_generations)"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./grpo_checkpoints",
        help="Output directory for checkpoints"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="/large_storage/hsulab/joetey/model_cache",
        help="Directory for caching downloaded models"
    )
    parser.add_argument(
        "--no-generate-evals",
        action="store_true",
        default=True,
        help="Don't regenerate eval sets (use existing)"
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        choices=[10, 25, 50, 100],
        default=10,
        help="Number of examples to include in prompt (10, 25, 50, or 100)"
    )

    args = parser.parse_args()

    # Create config from args
    config = GRPOTrainingConfig(
        model_name=args.model,
        num_train_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_generations=args.num_generations,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
    )

    # Train
    if args.program:
        train_single_program(
            args.program,
            config,
            generate_evals=not args.no_generate_evals,
            num_examples=args.num_examples
        )
    elif args.level:
        train_level(
            args.level,
            config,
            generate_evals=not args.no_generate_evals,
            num_examples=args.num_examples
        )


if __name__ == "__main__":
    main()
