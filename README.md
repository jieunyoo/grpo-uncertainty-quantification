# grpo-uncertainty-quantification

# Uncertainty Quantification in Large Language Models

A controlled study of probability estimation, reinforcement learning, 
and statistical generalization using a particle physics-inspired 
signal/background classification problem.

## Project Overview

This project investigates whether reinforcement learning with verifiable 
rewards (RLVR) can improve the ability of a small language model to 
estimate probabilities and quantify uncertainty.

A synthetic binary classification problem with an analytically known 
Bayesian posterior is used to distinguish classification performance 
from accurate probability estimation.

The study is divided into three experiments:

| Experiment | Methodology | Objective |
|---|---|---|
| 01 — GRPO Fine-Tuning | Qwen3-0.6B with accuracy and Brier reward functions | Investigate the effect of different training objectives on uncertainty estimation |
| 02 — Conventional Machine Learning | Logistic regression and fully connected neural networks | Establish conventional ML benchmarks using the same datasets |
| 03 — Statistical Generalization | Evaluation under modified statistical assumptions | Investigate whether the LLMs can generalize beyond the original training problem |

## Key Findings

- GRPO fine-tuning improved classification accuracy from 75.4% to 87.4%
  and increased valid response rates from 89.4% to 100% on the original
  held-out evaluation dataset.

- Both reward functions reduced posterior estimation error, but neither
  consistently produced better uncertainty estimates than the other.

- Logistic regression and small neural networks reproduced the analytical
  posterior substantially more accurately than the LLMs.

- The GRPO-trained models retained the original classification decision
  boundary even when the distribution assumptions and prior probabilities
  were changed.

- Reversing the signal and background distributions resulted in incorrect
  classification decisions for all 50 evaluation examples for both
  GRPO-trained models.

## Conclusion

Although reinforcement learning improved performance on the original
task, these improvements did not translate into reliable statistical
generalization. The results are consistent with the models learning a
task-specific relationship between the observed feature and the predicted
class rather than a general procedure for Bayesian inference.

The study highlights the distinction between classification accuracy,
probability estimation, instruction-following, and generalization.

These findings are specific to the model, training configurations,
and evaluation conditions investigated.

## Technologies

- Python, PyTorch, NumPy, pandas, scikit-learn, and Matplotlib
- Hugging Face Transformers, TRL, PEFT, and Unsloth
- Group Relative Policy Optimization (GRPO)
- Low-Rank Adaptation (LoRA) and 4-bit quantization
- Google Colab and local NVIDIA RTX 4070 GPU (WSL)




## Experiment 01

LLMs could be given a description of a statistical problem and be asked to report an estimate. In principle, the LLM could be asked to solve different problems involving different distributions, without building a specialized classifier for each distribution. This work is a study of uncertainty estimation for such distributions in a small language model using reinforcement learning with verifiable rewards (RLVR).

**Research question:** Does optimizing classification accuracy also improve probability estimation, or is a probability-sensitive reward needed?

**LLM Model**: Qwen3-0.6B 


## 1. Problem

Consider a measured feature $x$ from a Gaussian distribution that is either signal or background. The signal distribution has a mean of +1 and standard deviation of 1, and the background distribution has a mean of -1 and a standard deviation of 1.

![Signal and background distributions](graph1.svg)

The graph above shows the signal and background distributions. The dotted line at x = 0.5 is an example observation.

In Bayesian classification, we start with the same prior for each independent observation. For our case, we make a simplification that both classes have equal prior probabilities, e.g., P(S) = 0.5 and P(B) = 0.5. In many experiments such as particle physics experiments, background events are much more abundant than signal events, but for this first pass, we assume equal priors.

Bayes theorem gives: 

$$
P(S\mid x)=\frac{P(x\mid S)P(S)}
{P(x\mid S)P(S)+P(x\mid B)P(B)}
$$

For our simple case of equal prior probabilities, Bayes' theorem simplifies to give 

$$
q(x)=P(S\mid x)=\frac{p(x\mid S)}{p(x\mid S)+p(x\mid B)},
$$

which can be rewritten as a sigmoid function,

$$
\frac{1}{1+e^{-2x}}.
$$

![Sigmoid function](graph2.svg)

The above graph shows the analytical posterior probability of signal. At x = 0.5, q(0.5) = 0.731. This indicates that an observation of x = 0.5 has a 73.1% probability of being signal (as opposed to being background).

### Dataset 

- Created a uniform grid on [-3, 3] with increments of 0.001. This gave 6000 intervals, and 6001 grid points (including both endpoints). We then randomly selected 1,000 training samples and 500 test samples without replacement; this insured no overlap in feature values (e.g,, all $x$ values were unique).
  - We used a uniform distribution to ensure coverage across the entire feature range.- 
  - For each $x$, we calculated the analytical posterior. $q(x)=\frac{1}{1+e^{-2x}}$.
  - We generated a binary class label by sampling from a Bernoulli distribution, $y\sim\mathrm{Bernoulli}(q(x))$. Each observation was assigned a signal label ($y=1$) with probability $q(x)$ and a background label ($y=0$) with probability $1-q(x)$.
  - Then, we asked the LLM to estimate the signal probability given $x$ and the distribution assumptions.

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

Reward standard-deviation scaling is disabled, so the advantage retains the magnitude of differences in reward. 

### Dr. GRPO (GRPO Done Right)
Dr. GRPO is a revised GRPO algorithm. It uses a constant as a fixed normalization loss. This reduces response-length effects. So, we are only seeking a probability as an output, a constant normalization loss is appropriate for us. The KL penalty is disabled. KL divergence measures how different two probability distributions are. Implementing a KL penalty generally discourages excessive deviation from the reference model.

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

**Samples**
- "All" refers to all samples
- The original model had 447 out of 500 valid responses, and thus 53 invalid responses. But, the two trained models had 500/500 or 100% valid responses. To ensure accurate comparison, the category "common valid" refers to a comparison of the 447 valid responses from the original model with the two new models.
- We told the models to only output a probability as a number and the output was limited to 32 tokens. But, in 53 of the cases, the original model ignored our instructions and instead started to explaining steps. With the our token limit, no probability output was thus given.

| Metric | Original | Accuracy-Trained | Brier-Trained |
|---|---:|---:|---:|
| Classification accuracy (all) | 75.4% | 87.4% | 87.4% |
| Classification accuracy (common valid) | 84.34% | 86.13% | 86.13% |
| Brier score (common valid) | 0.13534 | 0.11699 | 0.11826 |
| Posterior MSE (common valid) | 0.04016 | 0.01382 | 0.01430 |
| Overconfident wrong predictions (all) | 2.2% | 2.4% | 3.4% |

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



## Experiment 02 — Conventional Machine Learning Benchmarks

### Motivation

To better understand the limitations of LLM-based probability estimation, we compare the GRPO-trained models with conventional machine learning classifiers.

The objective is to investigate whether simpler models can recover the analytical Bayesian posterior more accurately using the same training data.

### Methodology

We reuse the original 1,000 training samples and 500 test samples from Experiment 01. The models receive the numerical feature $x$ as input and are trained using the sampled binary class label $y$. 

Three conventional models are considered:

| Model | Training Objective | Trainable Parameters |
|---|---|---:|
| Logistic regression | Binary cross-entropy | 2 |
| Fully connected NN (BCE) | Binary cross-entropy | 321 |
| Fully connected NN (Brier) | Brier loss | 321 |

Logistic regression estimates the probability using

$$
p(x)=\frac{1}{1+e^{-(wx+b)}}.
$$

The theoretical optimal parameters for our statistical problem are $w=2$ and $b=0$.

Both neural networks use two hidden layers of 16 neurons, Tanh activation functions, and a sigmoid output. They are trained with identical initialization and optimization settings.

### Neural Network Training Configuration

| Parameter | Setting |
|---|---|
| Architecture | 1 → 16 → 16 → 1 |
| Hidden activation | Tanh |
| Output activation | Sigmoid |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Epochs | 300 |
| Batch size | 1,000 |
| Random seed | 3407 |
| Device | CPU |

### Results

Probability estimation errors are compared using the same 447 test examples for which all models returned valid predictions. Overall classification accuracy includes all 500 test examples.

| Model | Overall Accuracy | Brier Score (Common Valid) | Posterior MSE (Common Valid) |
|---|---:|---:|---:|
| Analytical posterior | 87.4% | 0.100859 | 0.000000 |
| Logistic regression | 87.4% | **0.100583** | **0.000126** |
| NN (BCE) | **87.8%** | 0.101187 | 0.000511 |
| NN (Brier) | **87.8%** | 0.101154 | 0.000431 |
| Original LLM | 75.4% | 0.135335 | 0.040156 |
| Accuracy-trained LLM | 87.4% | 0.116990 | 0.013818 |
| Brier-trained LLM | 87.4% | 0.118259 | 0.014297 |

### Key Findings

- All conventional models accurately reproduce the analytical sigmoid curve.
- The small neural networks also substantially outperform the LLMs in probability estimation.
- Logistic regression performs particularly well because its functional form matches the underlying analytical posterior.


### Interpretation and Future Direction

Conventional machine learning models are more suitable for this specific, fixed statistical problem. However, our trained classifiers do not directly accommodate changes in the underlying distributions because they receive only the observed feature as input.

An LLM could potentially estimate probabilities across different statistical problems by interpreting new distribution assumptions and class priors provided through natural-language prompts.

The next stage of this project will investigate whether reinforcement learning improves this statistical generalization capability, rather than simply reinforcing a problem-specific classification rule.



# Experiment 03 — Statistical Generalization

## Objective

Investigate whether the original and GRPO-trained language models
can adapt their probability estimates to changes in the underlying
statistical assumptions without additional training.

While Experiment 01 demonstrated improved classification and
probability estimation, it remained unclear whether the models
learned a general statistical relationship or specialized in the
original classification problem.

## Statistical Configurations

Five configurations were evaluated by modifying the Gaussian
distribution parameters and prior probabilities.

Both signal and background distributions have unit variance.

| Configuration | Signal mean | Background mean | Signal prior |
|---|---:|---:|---:|
| Baseline | +1 | -1 | 0.5 |
| Greater overlap | +0.5 | -0.5 | 0.5 |
| Greater separation | +2 | -2 | 0.5 |
| Reduced signal prior | +1 | -1 | 0.1 |
| Reversed classes | -1 | +1 | 0.5 |

For each configuration, the analytical posterior is calculated
using Bayes' theorem:

$$
q(x)=P(S\mid x)=
\frac{\pi_S f_S(x)}
{\pi_S f_S(x)+(1-\pi_S)f_B(x)}
$$

where $\pi_S$ is the signal prior probability and $f_S(x)$ and
$f_B(x)$ are the corresponding probability density functions.

## Evaluation Methodology

- Evaluate the original Qwen3-0.6B model and both GRPO-trained
  models from Experiment 01.
- Generate 50 previously unseen feature values and reuse them
  across all five statistical configurations.
- Provide the models with the distribution assumptions, prior
  probabilities, and observed feature value.
- Evaluate a total of 750 LLM responses without updating any
  model weights.
- Compare the predicted probabilities with the analytical posterior.

## Results

### Agreement with the Bayesian Classification Decision

| Configuration | Original | Accuracy GRPO | Brier GRPO |
|---|---:|---:|---:|
| Baseline | 86% | 100% | 100% |
| Greater overlap | 94% | 100% | 100% |
| Greater separation | 88% | 100% | 100% |
| Reduced signal prior | 76% | 84% | 84% |
| Reversed classes | 2% | 0% | 0% |

Invalid responses are counted as incorrect predictions.

### Posterior Mean Squared Error

The posterior MSE measures the difference between the predicted
probability $p(x)$ and analytical posterior $q(x)$:

$$
\mathrm{MSE}=\frac{1}{N}\sum_{i=1}^{N}
\left(p(x_i)-q(x_i)\right)^2
$$

The comparison uses feature values for which all three models
returned valid probabilities within each configuration.

| Configuration | Common valid samples | Original | Accuracy GRPO | Brier GRPO |
|---|---:|---:|---:|---:|
| Baseline | 46 | 0.04372 | 0.01852 | 0.01850 |
| Greater overlap | 48 | 0.02980 | 0.02605 | 0.02736 |
| Greater separation | 48 | 0.05579 | 0.02833 | 0.02709 |
| Reduced signal prior | 50 | 0.12472 | 0.07728 | 0.07850 |
| Reversed classes | 25 | 0.33916 | 0.36221 | 0.39135 |

### Posterior Comparison

![Posterior comparison](runs/003_statistical_generalization_50examples/posterior_comparison.png)

## Interpretation

- Both GRPO-trained models returned valid numerical probabilities
  for every evaluation example across all five configurations.

- Both models improved posterior estimation relative to the original
  model in four of the five statistical configurations.

- Perfect classification agreement in the baseline, greater overlap,
  and greater separation configurations does not necessarily indicate
  statistical generalization, since these configurations share the
  same decision boundary at $x=0$.

- For all 50 feature values, both GRPO-trained models maintained
  their original classification decisions across all five configurations.

- Neither model successfully adapted its decision boundary to the
  reduced signal prior or reversed class distributions.

## Example: Reversed Class Distributions

For the baseline configuration, the analytical posterior is

$$
q(x)=\frac{1}{1+e^{-2x}}.
$$

Reversing the signal and background distributions gives

$$
q_{\mathrm{reversed}}(x)=\frac{1}{1+e^{2x}}.
$$

Consider an observed feature value of $x=-1.014$:

| Model | Baseline probability | Reversed probability |
|---|---:|---:|
| Analytical posterior | 0.1163 | 0.8837 |
| Original LLM | 0.114 | 0.114 |
| Accuracy GRPO | 0.014 | 0.100 |
| Brier GRPO | 0.014 | 0.014 |

Although the analytical signal probability changes from approximately
12% to 88%, none of the models correctly adjusts its classification
decision.

## Conclusion

GRPO improved instruction-following and probability estimation
but did not produce reliable statistical generalization.

The results are consistent with the models relying on a learned
association between the sign of the observed feature and the
predicted class rather than performing general Bayesian inference.


## References

- [Qwen3-0.6B Model Card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Unsloth Qwen3 4-bit Model](https://huggingface.co/unsloth/Qwen3-0.6B-bnb-4bit)
- [Hugging Face TRL: GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer)
