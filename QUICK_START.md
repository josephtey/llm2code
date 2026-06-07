# Quick Start Guide

## Running the Updated Pipeline

### 1. Training with GRPO (with examples)

```bash
# Train fizzbuzz with 10 examples
python train_grpo.py --program fizzbuzz_single --num-examples 10 --epochs 2

# Train with 25 examples
python train_grpo.py --program fizzbuzz_single --num-examples 25 --epochs 2

# Train with 50 examples
python train_grpo.py --program fizzbuzz_single --num-examples 50 --epochs 2

# Train with 100 examples (or closest available)
python train_grpo.py --program fizzbuzz_single --num-examples 100 --epochs 2
```

### 2. Running Baseline (NO training)

```bash
# Run baseline - samples 100 programs for each n_examples config
python baseline_sampler.py --program fizzbuzz_single --num-samples 100

# Custom number of samples
python baseline_sampler.py --program fizzbuzz_single --num-samples 50
```

### 3. Viewing Results

**Wandb:**
- Training runs: Project "lm2code", tagged with program name and level
- Baseline runs: Tagged with "baseline"
- Metrics: `baseline/n{N}/mean_reward`, `baseline/n{N}/reward_histogram`, etc.

**Local Logs:**
- Training: `training_logs/{program_name}/{timestamp}/`
- Baseline: `baseline_logs/{program_name}/{timestamp}/`

### 4. Testing

```bash
# Run all tests
python test_changes.py

# Should output: ✅ ALL TESTS PASSED!
```

## Example Workflow

### Compare Baseline vs GRPO

1. **Run baseline first:**
```bash
python baseline_sampler.py --program fizzbuzz_single --num-samples 100
```

2. **Then train with GRPO:**
```bash
python train_grpo.py --program fizzbuzz_single --num-examples 10 --epochs 2
python train_grpo.py --program fizzbuzz_single --num-examples 25 --epochs 2
python train_grpo.py --program fizzbuzz_single --num-examples 50 --epochs 2
python train_grpo.py --program fizzbuzz_single --num-examples 100 --epochs 2
```

3. **Compare in wandb:**
   - Look at shaped rewards for baseline vs trained models
   - See which num_examples works best

## Important Notes

1. **Curated Examples:** Pre-computed for all programs (run `python curate_examples.py` if needed)

2. **Anonymization:** All Level 4 programs use anonymized terms to prevent AI cheating

3. **Shaped Reward:** Both baseline and training use same reward shaping (baseline=0, scale=1)

4. **Temperature:** Baseline uses higher temperature (0.9) for diversity vs training (0.7)

5. **Num Samples:**
   - **Baseline:** 100 samples per configuration (10, 25, 50, 100 examples)
   - **Training:** 8 generations per batch

## Troubleshooting

**Error: Curated examples not found**
```bash
# Regenerate curated examples
python curate_examples.py
```

**Error: Eval set not found**
```bash
# Regenerate eval sets
python eval_sets.py
```

**Wandb not logging**
```bash
# Make sure wandb is initialized
wandb login
```
