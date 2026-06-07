"""
GRPO (Group Relative Policy Optimization) Training Script
Based on: https://huggingface.co/learn/llm-course/en/chapter12/5
"""

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer
import wandb


class GenerationLoggerCallback(TrainerCallback):
    """Custom callback to log generations and their reward scores for interpretability."""

    def __init__(self, tokenizer, ideal_length):
        self.tokenizer = tokenizer
        self.ideal_length = ideal_length
        self.step_count = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        """Called when logging occurs during training."""
        # Only log every few steps to avoid overwhelming output
        if state.global_step % 10 == 0 or state.global_step < 5:
            if logs:
                print(f"\n{'='*80}")
                print(f"Step {state.global_step} - Training Metrics:")
                for key, value in logs.items():
                    if isinstance(value, (int, float)):
                        print(f"  {key}: {value:.4f}")
                print(f"{'='*80}\n")

    def on_step_end(self, args, state, control, **kwargs):
        """Called at the end of each training step."""
        # Access model outputs if available
        if hasattr(kwargs, 'model_outputs'):
            self.log_generations_and_rewards(kwargs['model_outputs'], state.global_step)


def main():
    print("="*80)
    print("GRPO Training with Generation & Reward Logging")
    print("="*80)
    # Authentication & Experiment Tracking
    print("Logging into Weights & Biases...")
    wandb.login()

    # Dataset Preparation
    print("Loading dataset...")
    dataset = load_dataset("mlabonne/smoltldr")
    print(f"Dataset loaded: {dataset}")

    # Model & Tokenizer Loading
    print("Loading model and tokenizer...")
    model_id = "HuggingFaceTB/SmolLM-135M-Instruct"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map="auto",
        attn_implementation="flash_attention_2",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    print(f"Model loaded: {model_id}")

    # LoRA Configuration
    print("Applying LoRA configuration...")
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora_config)
    print("LoRA adapters applied")

    # Reward Function with Logging
    # Define objective behavior—in this case, generating 50-token completions
    ideal_length = 50
    generation_counter = {"count": 0}  # Using dict to allow mutation in nested function

    def reward_len(completions, **kwargs):
        """Compute rewards and log generations for interpretability."""
        rewards = [-abs(ideal_length - len(completion)) for completion in completions]

        # Log generations and rewards periodically
        generation_counter["count"] += 1
        if generation_counter["count"] % 5 == 0 or generation_counter["count"] <= 3:
            print(f"\n{'='*80}")
            print(f"Generation Batch #{generation_counter['count']}")
            print(f"{'='*80}")
            for i, (completion, reward) in enumerate(zip(completions, rewards)):
                decoded_text = tokenizer.decode(completion, skip_special_tokens=True)
                print(f"\n[Generation {i+1}/{len(completions)}]")
                print(f"  Length: {len(completion)} tokens (target: {ideal_length})")
                print(f"  Reward: {reward:.2f}")
                print(f"  Text: {decoded_text[:200]}{'...' if len(decoded_text) > 200 else ''}")
            print(f"{'='*80}")
            print(f"Batch Statistics:")
            print(f"  Mean reward: {sum(rewards)/len(rewards):.2f}")
            print(f"  Min reward: {min(rewards):.2f}")
            print(f"  Max reward: {max(rewards):.2f}")
            print(f"{'='*80}\n")

        return rewards

    print(f"Reward function configured (ideal length: {ideal_length} tokens)")
    print(f"Generations and rewards will be logged periodically for interpretability")

    # Training Configuration & Execution
    print("Setting up training configuration...")
    training_args = GRPOConfig(
        output_dir="GRPO",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        max_prompt_length=512,
        max_completion_length=96,
        num_generations=8,
        optim="adamw_8bit",
        num_train_epochs=1,
        bf16=True,
        report_to=["wandb"],
        logging_steps=1,
    )

    # Create callback for additional logging
    callback = GenerationLoggerCallback(tokenizer=tokenizer, ideal_length=ideal_length)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_len],
        args=training_args,
        train_dataset=dataset["train"],
        callbacks=[callback],
    )

    print("\nInitializing wandb and starting training...")
    print("Watch for generation samples and reward scores below!\n")
    wandb.init(project="GRPO")
    trainer.train()

    print("Training completed!")

    # Save the final model
    print("Saving model...")
    trainer.save_model("GRPO/final_model")
    print("Model saved to GRPO/final_model")


if __name__ == "__main__":
    main()
