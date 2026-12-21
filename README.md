# grpo-uncertainty-quantification

## Experiment 01

This is a study of uncertainty estimation in a small language model using reinforcement learning with verifiable rewards (RLVR).

**Research question:** Does optimizing classification accuracy also improve probability estimation, or is a probability-sensitive reward needed?

**LLM Model**: Qwen3-0.6B 


## 1. Statistical Problem

Consider a measured feature $x$ from either signal (S) or background (B): $x\mid S\sim\mathcal{N}(1,1),\qquad x\mid B\sim\mathcal{N}(-1,1).$

Both classes have unit variance and equal prior probabilities. Bayes' theorem gives $ q(x)=P(S\mid x)=\frac{p(x\mid S)}{p(x\mid S)+p(x\mid B)}=\frac{1}{1+e^{-2x}}.$

For example, at $x=0$ the signal probability is 0.5, whereas at $x=2$ it is approximately 0.982.

### Dataset 

- Generated 1,000 training examples and 500 distinct held-out examples from a uniform grid on [-3, 3], without feature-value overlap.
- Sampled each binary label from the corresponding posterior: $y\sim\mathrm{Bernoulli}(q(x))$.
- Gave the model the distribution assumptions and observed feature, but not the true posterior or sampled label.
- The feature values are sampled from a grid to cover different levels of ambiguity, rather than directly from the Gaussian mixture. The known conditional posterior provides an analytical reference for evaluating the model.

## 2. Reward Functions

The model returns a single probability $p\in[0,1]$. A prediction is classified as signal if $p\geq0.5$.

| Training Configuration | Reward | Objective |
|---|---|---|
| Accuracy | 1 if the predicted class is correct; 0 otherwise | Correct classification |
| Brier | $1-(p-y)^2$ | Accurate probability estimation |

Both configurations assign a reward of -1 to invalid responses.

The expected Brier loss is

$$
\mathbb{E}_{y\mid x}[(p-y)^2]
=q(x)(1-q(x))+(p-q(x))^2.
$$

The first term represents irreducible class uncertainty. The second represents the error in the probability estimate. The expected loss is minimized at the true probability $p=q(x)$.

Unlike the accuracy reward, the Brier reward distinguishes probabilities that predict the same class.

## 3. Training Methodology

### Group Relative Policy Optimization (GRPO)

GRPO compares four candidate responses generated for the same input. Each candidate is assigned a reward and an advantage relative to the group mean:

$$
A_i=r_i-\bar r
$$

where

$$
\bar r=\frac{1}{G}\sum_{j=1}^{G}r_j,\qquad G=4.
$$

- $r_i$: reward assigned to candidate response $i$.
- $\bar r$: mean reward of the group.
- $A_i$: relative advantage of candidate response $i$.
- $G$: number of candidate responses generated per prompt.

Reward standard-deviation scaling is disabled, so the advantage retains the magnitude of differences in reward. Dr. GRPO uses fixed loss normalization to reduce response-length effects. The KL penalty is disabled.

### Low-Rank Adaptation (LoRA)

We use 4-bit quantization and LoRA to reduce GPU memory requirements. The original weights remain frozen, and only the low-rank adapter parameters are updated:

$$
W_{\mathrm{eff}}=W_0+\frac{\alpha}{r}BA.
$$

Both training configurations start independently from the same original model, using the same data, seed, and hyperparameters.

### Training Configuration

| Parameter | Setting |
|---|---|
| Model | Qwen3-0.6B (Unsloth 4-bit) |
| Hardware | NVIDIA RTX 4070 Laptop GPU (8 GB VRAM) |
| Environment | Ubuntu WSL |
| Training examples | 1,000 |
| Evaluation examples | 500 |
| Optimizer steps | 250 per configuration |
| Generations per prompt | 4 |
| Batch size | 1 |
| Gradient accumulation steps | 4 |
| Learning rate | 5e-6 |
| LoRA rank / alpha | 16 / 16 |
| Optimizer | `paged_adamw_8bit` |
| Precision | FP16 |
| Maximum sequence length | 512 tokens |
| Maximum prompt length | 256 tokens |
| Maximum completion length | 32 tokens |
| Loss normalization | Dr. GRPO |
| Reward scaling | Disabled |
| KL coefficient | 0 |
| Thinking mode | Disabled |
| vLLM | Disabled |
| Checkpoint interval | 25 steps |
| Training seed | 3407 |

## 4. Results

All three models are evaluated on the same 500 held-out examples using greedy decoding.

Invalid outputs count as incorrect for overall accuracy. For probability errors, we also compare the 447 examples with valid predictions from all three models.

| Metric | Original | Accuracy-Trained | Brier-Trained |
|---|---:|---:|---:|
| Valid output rate | 89.4% | **100%** | **100%** |
| Classification accuracy (all) | 75.4% | **87.4%** | **87.4%** |
| Classification accuracy (common valid) | 84.34% | **86.13%** | **86.13%** |
| Brier score (common valid) | 0.13534 | **0.11699** | 0.11826 |
| Posterior MSE (common valid) | 0.04016 | **0.01382** | 0.01430 |
| Overconfident wrong predictions (all) | **2.2%** | 2.4% | 3.4% |

Posterior mean squared error (MSE) measures deviation from the exact Bayesian posterior:

$$
\mathrm{MSE}_{\mathrm{posterior}}
=\frac{1}{N}\sum_{i=1}^{N}(p_i-q(x_i))^2.
$$

Unlike classification accuracy, posterior MSE directly measures the quality of the estimated probability.

### Paired Statistical Comparison

The table shows changes in posterior MSE for the same 447 valid examples, with approximate 95% confidence intervals obtained from 2,000 paired bootstrap resamples.

| Comparison | Difference in MSE | 95% Confidence Interval |
|---|---:|---:|
| Accuracy - Original | -0.02634 | [-0.03419, -0.01953] |
| Brier - Original | -0.02586 | [-0.03294, -0.01881] |
| Brier - Accuracy | +0.00048 | [-0.00031, +0.00135] |

Both trained models reduce posterior MSE by approximately 65%. There is no clear difference between the two reward functions within the evaluation-sample uncertainty.

### Uncertainty Near the Decision Boundary
- Both trained models have the same accuracy as the analytical classifier (87.4%).
- But, their numerical probabilities are inaccurate near the decision boundary.

Selected individual predictions:

| Measured $x$ | True Posterior | Original | Accuracy-Trained | Brier-Trained |
|---:|---:|---:|---:|---:|
| -0.037 | 0.482 | 0.037 | 0.037 | 0.037 |
| -0.029 | 0.486 | 0.010 | 0.010 | 0.010 |
| +0.034 | 0.517 | 0.9915 | 0.9917 | 0.976 |
| +0.058 | 0.529 | 0.958 | 0.857 | 0.958 |

Neither trained model reports a probability between 0.4 and 0.6 (inclusive) on any of the 500 held-out examples.

### Key Findings

- Both GRPO training configurations improve response validity, classification accuracy, and probability estimation relative to the original model.
- Improved response formatting accounts for 52 of the 60 additional correct predictions. However, the improvement in posterior MSE persists when comparing only common valid responses.
- Both models recover the optimal Bayesian classification boundary on the held-out dataset.
- Brier optimization does not show a clear advantage over accuracy optimization at this training budget.
- Correct classification does not guarantee reliable uncertainty estimates. Both trained models remain excessively confident near the decision boundary.

## 5. Configuration

The notebook `01_qwen_grpo_uncertainty_staged_local.ipynb` runs locally in a Python 3.12 environment with a CUDA-enabled PyTorch installation.

### Libraries

| Library | Purpose |
|---|---|
| PyTorch | Model training and GPU computation |
| Unsloth | Memory-efficient fine-tuning |
| Transformers | Model loading and text generation |
| TRL | GRPO implementation |
| PEFT | Low-rank adaptation |
| bitsandbytes | Quantization and memory-efficient optimization |
| Datasets | Dataset preparation |
| NumPy / pandas | Statistical analysis and result processing |
| Matplotlib | Visualization |

### Local Execution

Activate the existing Python environment and launch JupyterLab:

```bash
cd ~/grpo-uncertainty-quantification
source .venv/bin/activate
jupyter lab --no-browser
```

**Stage 1:** Run all notebook cells with

```python
RUN_BRIER = False
```

This trains the accuracy configuration and evaluates it alongside the original model.

**Stage 2:** Change the setting to

```python
RUN_BRIER = True
```

This trains the Brier configuration independently and compares all three models.

Completed predictions and training checkpoints are reused. Keep the same settings, package versions, and run directory between stages.

### Results Directory

```text
runs/001_staged_250steps_local/
├── run_settings.json
├── software_versions.json
├── train_data.csv
├── test_data.csv
├── accuracy/
│   ├── adapter/
│   ├── checkpoints/
│   └── training_history.csv
├── brier/
│   ├── adapter/
│   ├── checkpoints/
│   └── training_history.csv
├── predictions_original.csv
├── predictions_accuracy.csv
├── predictions_brier.csv
├── comparison_accuracy/
└── comparison_all/
    ├── evaluation_summary.csv
    ├── paired_comparisons.csv
    ├── per_example.csv
    ├── calibration_bins.csv
    ├── posterior_comparison.png
    ├── calibration.png
    └── training_rewards.png
```

## References

- [Qwen3-0.6B Model Card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Unsloth Qwen3 4-bit Model](https://huggingface.co/unsloth/Qwen3-0.6B-bnb-4bit)
- [Hugging Face TRL: GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer)
