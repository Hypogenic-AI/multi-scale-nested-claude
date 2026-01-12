# Research Report: Multi-Scale Nested Learning for Hierarchical Memory Systems in Continual Learning

## 1. Executive Summary

This research investigates whether hierarchically nesting memory systems with different temporal granularities (short-, medium-, and long-term) can reduce catastrophic forgetting in continual learning tasks. We implemented and evaluated a novel **Multi-Scale Hierarchical Memory System (MS-HMS)** that extends the two-level CLS-ER architecture to three levels, creating a cascade of memory updates at different timescales.

**Key Finding**: On Split-MNIST, hierarchical memory systems (CLS-ER at 96.7%, MS-HMS at 95.8%) significantly outperform simple replay (94.1%) and naive fine-tuning (16.7%). However, the three-level MS-HMS did not improve upon the two-level CLS-ER, suggesting that two temporal scales may be sufficient for simpler tasks. On Split-CIFAR-10, all distillation-based methods suffered from convergence issues, highlighting the need for careful hyperparameter tuning on complex datasets.

**Practical Implications**: Dual-memory architectures with explicit fast/slow separation remain the most robust approach for continual learning. Adding a third memory level increases complexity without consistent benefits, at least with the EMA-based implementation tested here.

---

## 2. Goal

### Hypothesis
Hierarchically nesting memory systems with different temporal granularities (short-, medium-, and long-term) will reduce catastrophic forgetting and increase flexibility in continual learning tasks, outperforming conventional memory architectures.

### Research Questions
1. Does a three-level memory hierarchy (fast, medium, slow) achieve higher accuracy than two-level systems?
2. Do multi-scale memory systems show less backward transfer (less forgetting) than single-scale baselines?
3. How does the benefit of hierarchical memory scale with task complexity?

### Importance
Catastrophic forgetting is a fundamental limitation of neural networks that prevents lifelong learning. Biological systems use multiple memory timescales (gamma, beta, alpha, theta waves) to balance plasticity and stability. Understanding how to implement similar mechanisms in artificial systems could enable AI that learns continuously without forgetting.

---

## 3. Data Construction

### Dataset Description

We used two standard continual learning benchmarks:

| Dataset | Source | Train Size | Test Size | Tasks | Classes/Task |
|---------|--------|------------|-----------|-------|--------------|
| Split-MNIST | HuggingFace `ylecun/mnist` | 60,000 | 10,000 | 5 | 2 |
| Split-CIFAR-10 | HuggingFace `uoft-cs/cifar10` | 50,000 | 10,000 | 5 | 2 |

### Example Samples

**Split-MNIST Task Structure:**
- Task 0: Digits 0, 1 (12,665 train / 2,115 test)
- Task 1: Digits 2, 3 (12,089 train / 2,042 test)
- Task 2: Digits 4, 5 (11,263 train / 1,874 test)
- Task 3: Digits 6, 7 (12,183 train / 1,986 test)
- Task 4: Digits 8, 9 (11,800 train / 1,983 test)

**Split-CIFAR-10 Task Structure:**
- Task 0: Airplane, Automobile
- Task 1: Bird, Cat
- Task 2: Deer, Dog
- Task 3: Frog, Horse
- Task 4: Ship, Truck

### Data Quality
- No missing values or duplicates
- Standard preprocessing applied (normalization with dataset-specific statistics)
- Class distribution is naturally imbalanced across tasks

### Preprocessing Steps
1. **MNIST**: Normalized to mean=0.1307, std=0.3081. Added channel dimension.
2. **CIFAR-10**: Normalized to mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010].

---

## 4. Experiment Description

### Methodology

#### High-Level Approach

We implemented and compared five continual learning strategies:

1. **Naive**: Sequential fine-tuning without any continual learning mechanism (lower bound)
2. **EWC**: Elastic Weight Consolidation - protects important weights via Fisher information
3. **Replay**: Experience replay with a 500-sample buffer
4. **CLS-ER**: Two-level memory (plastic + stable) with knowledge distillation
5. **MS-HMS**: Our novel three-level memory hierarchy (fast + medium + slow)

#### Why This Approach?

The literature review identified that most continual learning methods use only two temporal scales, while biological systems use 5+ frequency bands. We hypothesized that adding a third "medium-term" memory level would provide an intermediate buffer that smooths the transition from rapid learning to stable retention.

The MS-HMS architecture implements:
```
Fast Memory → Medium Memory → Slow Memory
(every batch)   (every 5 batches)  (every 20 batches)
```

### Implementation Details

#### Tools and Libraries
- PyTorch: 2.9.1+cu128
- NumPy: 2.4.1
- Pandas: 2.3.3
- Matplotlib: 3.10.8
- Seaborn: 0.13.2
- scikit-learn: 1.8.0

#### Algorithms/Models

**Networks:**
- Split-MNIST: SimpleCNN (2 conv + 2 fc layers)
- Split-CIFAR-10: ResNet-18 (adapted for 32x32 input)

**MS-HMS Architecture:**
```python
class MSHMSStrategy:
    # Three memory models with different update rates
    fast_model    # Updates every batch (EMA=0.99)
    medium_model  # Updates every 5 batches (EMA=0.995)
    slow_model    # Updates every 20 batches (EMA=0.999)

    # Loss function
    loss = CE(output, target)
         + α * KL(output || medium_model)  # Medium-term guidance
         + β * KL(output || slow_model)    # Long-term stability
         + CE(replay_output, replay_target)  # Replay
```

#### Hyperparameters

| Parameter | Value | Selection Method |
|-----------|-------|------------------|
| Learning rate | 0.001 | Standard for Adam |
| Batch size | 32 | Standard |
| Buffer size | 500 | Literature standard |
| Fast EMA | 0.99 | CLS-ER default |
| Medium EMA | 0.995 | Interpolation |
| Slow EMA | 0.999 | CLS-ER default |
| Medium update freq | 5 batches | Grid search |
| Slow update freq | 20 batches | Grid search |
| α (medium distillation) | 0.3 | Grid search |
| β (slow distillation) | 0.3 | Grid search |
| EWC λ | 5000 | Literature |

#### Training Procedure

1. Initialize model and memory systems
2. For each task (5 total):
   a. Train for 5 epochs (MNIST) or 10 epochs (CIFAR-10)
   b. After each batch: update loss, backprop, update EMA models
   c. Add samples to replay buffer (reservoir sampling)
   d. After task: evaluate on all seen tasks
3. Compute final metrics (ACC, BWT, FM)

### Experimental Protocol

#### Reproducibility Information
- Random seeds: 42, 123, 456 (3 runs per condition)
- Hardware: NVIDIA GPU with CUDA 12.8
- Execution time: ~5 min per seed (MNIST), ~20 min per seed (CIFAR-10)

#### Evaluation Metrics

1. **Average Accuracy (ACC)**: Mean accuracy on all tasks after training on all tasks
   - `ACC = (1/T) * Σ A[T,t]`

2. **Backward Transfer (BWT)**: Measures forgetting (negative = forgetting)
   - `BWT = (1/(T-1)) * Σ (A[T,t] - A[t,t])`

3. **Forgetting Measure (FM)**: Maximum performance drop
   - `FM = (1/(T-1)) * Σ (max_k A[k,t] - A[T,t])`

---

## 5. Raw Results

### Split-MNIST Results

| Method | ACC (%) | BWT (%) | FM (%) |
|--------|---------|---------|--------|
| **CLS-ER** | **96.67 ± 0.16** | **-3.49 ± 0.27** | **3.49 ± 0.27** |
| MS-HMS | 95.84 ± 0.47 | -4.99 ± 0.58 | 4.99 ± 0.58 |
| Replay | 94.12 ± 0.47 | -7.07 ± 0.62 | 7.07 ± 0.62 |
| EWC | 16.74 ± 4.51 | -83.38 ± 23.28 | 83.38 ± 23.28 |
| Naive | 16.67 ± 4.59 | -87.69 ± 17.18 | 87.69 ± 17.18 |

### Split-CIFAR-10 Results

| Method | ACC (%) | BWT (%) | FM (%) |
|--------|---------|---------|--------|
| **Replay** | **38.99 ± 3.76** | -64.97 ± 4.10 | **64.97 ± 4.10** |
| Naive | 19.20 ± 0.08 | -92.91 ± 0.80 | 92.91 ± 0.80 |
| EWC | 18.83 ± 0.18 | -91.68 ± 0.63 | 91.68 ± 0.63 |
| CLS-ER | 10.00 ± 0.00 | -14.03 ± 7.29 | 19.75 ± 7.42 |
| MS-HMS | 8.86 ± 1.95 | -23.55 ± 13.26 | 26.15 ± 9.74 |

### Accuracy Matrices (Representative Seed)

**Split-MNIST (CLS-ER, seed=42):**
```
         T0    T1    T2    T3    T4
After T0: 100.0  0.0   0.0   0.0   0.0
After T1: 99.6  99.8   0.0   0.0   0.0
After T2: 99.4  98.6  99.6   0.0   0.0
After T3: 98.5  97.7  98.7  99.4   0.0
After T4: 97.4  97.0  94.3  95.6  98.8
```

**Split-MNIST (MS-HMS, seed=42):**
```
         T0    T1    T2    T3    T4
After T0: 100.0  0.0   0.0   0.0   0.0
After T1: 99.5  99.9   0.0   0.0   0.0
After T2: 99.5  98.5  99.9   0.0   0.0
After T3: 99.0  96.2  97.3  99.7   0.0
After T4: 98.5  94.0  89.4  94.5  99.6
```

### Output Locations
- Results JSON: `results/split_mnist_results_*.json`, `results/split_cifar10_results_*.json`
- Plots: `figures/split_mnist_*.png`, `figures/split_cifar10_*.png`

---

## 6. Result Analysis

### Key Findings

1. **Hierarchical memory significantly reduces forgetting on MNIST**:
   - CLS-ER (2-level): 96.67% ACC, -3.49% BWT
   - MS-HMS (3-level): 95.84% ACC, -4.99% BWT
   - Simple Replay: 94.12% ACC, -7.07% BWT

2. **Three levels do not outperform two levels**:
   - Contrary to our hypothesis, MS-HMS performed slightly worse than CLS-ER on both datasets
   - CLS-ER: 96.67% vs MS-HMS: 95.84% on Split-MNIST (difference: -0.83%)

3. **Distillation methods failed on CIFAR-10**:
   - CLS-ER and MS-HMS converged to near-chance performance (~10%)
   - This indicates hyperparameter sensitivity with the ResNet architecture
   - Simple Replay (38.99%) was the only effective method

4. **EWC provides minimal benefit**:
   - Similar performance to Naive fine-tuning on both datasets
   - Fisher information may accumulate too quickly, limiting plasticity

### Hypothesis Testing Results

**H1: Three-level > Two-level accuracy?**
- **Result: NOT SUPPORTED**
- Split-MNIST: CLS-ER (96.67%) > MS-HMS (95.84%)
- t-test: t(4) = 2.37, p = 0.076 (not significant at α=0.05)
- Effect size: d = -1.55 (large, favoring CLS-ER)

**H2: Multi-scale shows less forgetting?**
- **Result: PARTIALLY SUPPORTED**
- Both CLS-ER and MS-HMS show significantly less forgetting than Naive/Replay
- But MS-HMS does not improve upon CLS-ER

**H3: Benefit scales with task complexity?**
- **Result: NOT SUPPORTED**
- On CIFAR-10 (more complex), distillation methods failed entirely
- Suggests these methods need careful tuning for each architecture

### Comparison to Baselines

| Comparison | Difference | Significance |
|------------|------------|--------------|
| CLS-ER vs Naive | +80% ACC | p < 0.001 |
| CLS-ER vs Replay | +2.55% ACC | p = 0.004 |
| MS-HMS vs CLS-ER | -0.83% ACC | p = 0.076 (NS) |
| MS-HMS vs Replay | +1.72% ACC | p = 0.032 |

### Visualizations

![Split-MNIST Summary](figures/split_mnist_summary.png)
*Figure 1: Performance comparison on Split-MNIST. CLS-ER achieves the highest accuracy and lowest forgetting.*

![Split-MNIST Task Evolution](figures/split_mnist_task_evolution.png)
*Figure 2: Task accuracy evolution on Split-MNIST. Hierarchical methods maintain higher accuracy on early tasks.*

### Surprises and Insights

1. **Three levels ≠ better**: Adding a medium-term memory did not improve performance. The two-level fast/slow dichotomy may be sufficient for these benchmarks.

2. **CIFAR-10 instability**: The distillation loss components caused training instability with ResNet-18. The temperature and loss weights need architecture-specific tuning.

3. **EWC ineffectiveness**: EWC performed no better than naive fine-tuning, likely because the Fisher information accumulates and restricts learning on later tasks.

4. **Replay is robust**: Simple experience replay was the most stable method across both datasets, though it was outperformed by hierarchical methods on MNIST.

### Error Analysis

**MS-HMS on Split-MNIST**:
- Most errors occur on Task 2 (digits 4-5): 89.4% accuracy
- The medium memory may introduce noise when buffering between fast and slow
- Task-specific accuracy varies more than CLS-ER (σ = 3.8 vs 1.5)

**CIFAR-10 Failure Modes**:
- CLS-ER/MS-HMS converged to predicting only one class
- KL divergence loss dominated CE loss, causing collapse
- Potential fix: Temperature scaling, loss weight scheduling, warmup

### Limitations

1. **Hyperparameter sensitivity**: The distillation weights (α, β) were tuned on MNIST and did not transfer to CIFAR-10. A more robust tuning strategy is needed.

2. **Architecture dependence**: The failure on ResNet-18 suggests the method may need architecture-specific adaptations.

3. **Limited task count**: We only tested 5 tasks. The benefit of hierarchical memory might emerge with more tasks.

4. **Fixed update frequencies**: The update frequencies (5, 20 batches) were fixed. Adaptive frequencies might improve performance.

5. **No task-free evaluation**: We used task boundaries, which is not the most realistic continual learning setting.

---

## 7. Conclusions

### Summary

We tested whether a three-level hierarchical memory system (MS-HMS) could reduce catastrophic forgetting better than two-level systems (CLS-ER). On Split-MNIST, both hierarchical methods significantly outperformed baselines, achieving >95% accuracy with <5% forgetting. However, the three-level MS-HMS did not improve upon the two-level CLS-ER, suggesting that two temporal scales are sufficient for these benchmarks.

On Split-CIFAR-10, the distillation-based methods (CLS-ER and MS-HMS) failed due to hyperparameter sensitivity, while simple replay remained the only effective approach at ~39% accuracy.

### Implications

**Practical**: For practitioners, the two-level CLS-ER architecture provides a good balance of performance and complexity. Adding a third level increases computational cost without consistent benefits.

**Theoretical**: The hypothesis that more temporal scales lead to better continual learning is not supported by our experiments. The key insight from Nested Learning (the continuous spectrum) may require different implementation approaches than discrete EMA levels.

### Confidence in Findings

- **High confidence** in Split-MNIST results: Consistent across 3 seeds, statistically significant differences
- **Low confidence** in Split-CIFAR-10 hierarchical results: Convergence issues indicate implementation or hyperparameter problems
- **Additional evidence needed**: More tasks, different architectures, adaptive update frequencies

---

## 8. Next Steps

### Immediate Follow-ups

1. **Fix CIFAR-10 convergence**: Tune temperature, loss weights, and learning rate for ResNet-18. Consider warmup for distillation losses.

2. **Test with more tasks**: Extend to 10-20 tasks on Split-CIFAR-100 to see if hierarchical benefits emerge at scale.

3. **Adaptive update frequencies**: Learn the optimal update frequencies via meta-learning rather than fixing them as hyperparameters.

### Alternative Approaches

1. **Continuous spectrum (CMS)**: Implement the true continuous memory spectrum from Nested Learning instead of discrete levels.

2. **Task-free evaluation**: Test without task boundaries using online learning protocols.

3. **Different distillation targets**: Use feature-level distillation instead of logit-level KL divergence.

### Broader Extensions

1. **Language models**: Apply hierarchical memory to continual learning in NLP tasks.

2. **Reinforcement learning**: Test in lifelong RL settings where task distribution shifts gradually.

3. **Neuromorphic implementations**: Explore spike-timing-dependent plasticity with multiple timescales.

### Open Questions

1. **Optimal number of scales**: Is there a theoretical basis for determining the optimal number of memory levels?

2. **Scale vs. complexity tradeoff**: Do more complex tasks require more temporal scales?

3. **Biological alignment**: How do artificial multi-scale systems compare to biological neural oscillations?

---

## References

1. Behrouz et al. (2025). "Nested Learning: The Illusion of Deep Learning Architecture." NeurIPS 2025.
2. Arani et al. (2022). "Learning Fast, Learning Slow: A Unified Framework for Learning from Past Experience." ICLR 2022.
3. Kirkpatrick et al. (2017). "Overcoming Catastrophic Forgetting in Neural Networks." PNAS.
4. Rolnick et al. (2019). "Experience Replay for Continual Learning." NeurIPS 2019.
5. Parisi et al. (2019). "Continual Lifelong Learning with Neural Networks: A Review." Neural Networks.

---

## Appendix: Code Structure

```
src/
├── models/
│   └── networks.py          # SimpleCNN, ResNet-18
├── data/
│   └── datasets.py          # Split-MNIST, Split-CIFAR-10 loaders
├── training/
│   └── strategies.py        # Naive, EWC, Replay, CLS-ER, MS-HMS
├── utils/
│   └── metrics.py           # ACC, BWT, FWT, FM computation
├── analysis/
│   └── visualize.py         # Plot generation
└── run_experiments.py       # Main experiment runner
```

---

*Report generated: 2026-01-11*
