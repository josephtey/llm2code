# GRPO Training Setup

This project implements GRPO (Group Relative Policy Optimization) training for language models using the TRL library, based on the [Hugging Face LLM Course Chapter 12.5](https://huggingface.co/learn/llm-course/en/chapter12/5).

## Overview

GRPO is used to fine-tune a SmolLM-135M-Instruct model on a text summarization task, with a reward function that encourages generating completions of approximately 50 tokens.

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Note: `flash-attn` may require specific CUDA versions and can take time to compile. If installation fails, you can modify the script to use standard attention instead.

### 2. Configure Weights & Biases

Make sure you have a wandb account and API key ready. The script will prompt you to log in when you run it.

Alternatively, you can set your API key beforehand:

```bash
export WANDB_API_KEY=your_api_key_here
```

### 3. Run Training

```bash
python train_grpo.py
```

## Configuration Details

### Model
- **Model ID**: `HuggingFaceTB/SmolLM-135M-Instruct` (135M parameters)
- **LoRA Configuration**:
  - Rank (r): 16
  - Alpha: 32
  - Target modules: all-linear

### Dataset
- **Dataset**: `mlabonne/smoltldr` (summarization dataset)

### Training Parameters
- **Learning rate**: 2e-5
- **Batch size**: 8 per device
- **Gradient accumulation steps**: 2
- **Max prompt length**: 512 tokens
- **Max completion length**: 96 tokens
- **Number of generations**: 8
- **Optimizer**: adamw_8bit
- **Epochs**: 1
- **Precision**: bf16

### Reward Function
The reward function penalizes deviations from the ideal completion length of 50 tokens:
```python
reward = -abs(ideal_length - completion_length)
```

## Hardware Requirements

- Training takes approximately 1 hour on an A10G GPU
- Requires CUDA-compatible GPU with bf16 support
- Recommended: 16GB+ VRAM

## Output

The trained model will be saved to:
- Checkpoints: `GRPO/`
- Final model: `GRPO/final_model/`

Training metrics will be logged to your Weights & Biases dashboard under the "GRPO" project.

## Customization

You can modify the following in `train_grpo.py`:

- **Ideal length**: Change the `ideal_length` variable to target different completion lengths
- **Model**: Change `model_id` to use a different base model
- **Dataset**: Replace with your own dataset
- **Reward function**: Implement custom reward functions for different objectives
- **Training parameters**: Adjust `GRPOConfig` parameters for different training dynamics

## Troubleshooting

### Flash Attention Installation Issues
If `flash-attn` fails to install, modify line 23 in `train_grpo.py`:
```python
# Change from:
attn_implementation="flash_attention_2",
# To:
attn_implementation="eager",
```

### CUDA Out of Memory
- Reduce `per_device_train_batch_size`
- Reduce `num_generations`
- Reduce `max_prompt_length` or `max_completion_length`

## References

- [Hugging Face LLM Course - GRPO Chapter](https://huggingface.co/learn/llm-course/en/chapter12/5)
- [TRL Documentation](https://huggingface.co/docs/trl)
- [PEFT Documentation](https://huggingface.co/docs/peft)
