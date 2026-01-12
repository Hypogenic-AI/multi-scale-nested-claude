# Research Plan: Multi-Scale Nested Learning for Hierarchical Memory Systems

## Research Question

**Primary Question**: Does hierarchically nesting memory systems with different temporal granularities (short-, medium-, and long-term) reduce catastrophic forgetting and increase flexibility in continual learning tasks compared to conventional memory architectures?

**Specific Hypotheses**:
1. H1: A three-level memory hierarchy (fast, medium, slow) will achieve higher average accuracy than two-level systems (CLS-ER) on continual learning benchmarks.
2. H2: Multi-scale memory systems will show lower backward transfer (less forgetting) compared to single-scale baselines.
3. H3: The benefit of hierarchical memory will be more pronounced as the number of tasks increases.

## Background and Motivation

The literature review reveals that:
- **Current approaches are limited**: Most methods use only 2 temporal scales (fast/slow), while biological systems use 5+ frequency bands (gamma, beta, alpha, theta, delta).
- **Nested Learning validates our hypothesis**: Google's CMS (Continuum Memory System) shows that multi-scale temporal hierarchies improve performance.
- **No direct 3-level implementation exists**: CLS-ER provides a strong 2-level foundation, but 3+ level systems are unexplored.
- **Gap in the literature**: No systematic comparison of 2-level vs 3-level vs continuous-spectrum memory systems.

This research fills the gap by:
1. Extending CLS-ER from 2 to 3 levels of memory
2. Comparing discrete levels vs. continuous spectrum approaches
3. Providing empirical evidence for the optimal number of temporal scales

## Hypothesis Decomposition

| Sub-Hypothesis | IV | DV | Test |
|----------------|----|----|------|
| H1a: 3-level > 2-level on Split-MNIST | Memory levels (2 vs 3) | Average Accuracy | t-test, effect size |
| H1b: 3-level > 2-level on Split-CIFAR-10 | Memory levels (2 vs 3) | Average Accuracy | t-test, effect size |
| H2: 3-level shows less forgetting | Memory levels | Backward Transfer | t-test |
| H3: Benefit scales with tasks | Number of tasks (5, 10) | Accuracy improvement | Regression |

## Proposed Methodology

### Approach

We will implement a **Multi-Scale Hierarchical Memory System (MS-HMS)** that extends CLS-ER by adding a third "medium-term" memory level. The architecture consists of:

1. **Fast Memory (Plastic Model)**: Updates every batch, high learning rate, captures new patterns rapidly
2. **Medium Memory**: Updates every N batches via EMA from fast memory, moderate retention
3. **Slow Memory (Stable Model)**: Updates every M batches via EMA from medium memory, long retention

This creates a cascade where knowledge flows: Fast → Medium → Slow, enabling both rapid adaptation and stable retention.

### Experimental Steps

#### Step 1: Implement Baselines (30 min)
- **Naive Fine-tuning**: Sequential training without CL methods (lower bound)
- **Experience Replay (ER)**: Simple replay with buffer size 500
- **EWC**: Elastic Weight Consolidation (regularization baseline)
- **CLS-ER**: Two-level memory baseline (plastic + stable)

Rationale: Establish performance floor and standard baselines for comparison.

#### Step 2: Implement MS-HMS (45 min)
- Three-level memory with configurable update frequencies
- EMA-based weight transfer between levels
- Combined loss from all memory levels

Rationale: Core contribution of this research.

#### Step 3: Run Split-MNIST Experiments (30 min)
- 5 tasks (digits 0-1, 2-3, 4-5, 6-7, 8-9)
- Simple CNN backbone (2 conv + 2 fc)
- 5 epochs per task, 3 random seeds

Rationale: Quick development, established benchmark.

#### Step 4: Run Split-CIFAR-10 Experiments (45 min)
- 5 tasks (2 classes each)
- ResNet-18 backbone
- 20 epochs per task, 3 random seeds

Rationale: More challenging, standard CL benchmark.

#### Step 5: Ablation Studies (30 min)
- Vary number of memory levels (1, 2, 3, 4)
- Vary EMA decay rates
- Test different update frequencies

Rationale: Understand which components contribute most.

### Baselines

| Method | Type | Expected Performance | Source |
|--------|------|---------------------|--------|
| Naive | Lower bound | ~20-40% final accuracy | Custom |
| ER | Simple replay | ~70-80% | Custom |
| EWC | Regularization | ~60-70% | Custom |
| CLS-ER (2-level) | Dual memory | ~80-85% | Literature |
| **MS-HMS (3-level)** | **Ours** | **Target: 85-90%** | **This work** |

### Evaluation Metrics

1. **Average Accuracy (ACC)**: Main metric
   - `ACC = (1/T) * Σ_t A_{T,t}` where A_{T,t} is accuracy on task t after training on all T tasks

2. **Backward Transfer (BWT)**: Forgetting measure
   - `BWT = (1/(T-1)) * Σ_t (A_{T,t} - A_{t,t})`
   - Negative BWT indicates forgetting

3. **Forgetting Measure (FM)**: Maximum performance drop
   - `FM = (1/(T-1)) * Σ_t (max_k(A_{k,t}) - A_{T,t})`

4. **Per-Task Accuracy Curves**: Track accuracy on each task over training

### Statistical Analysis Plan

- **Significance Level**: α = 0.05
- **Primary Test**: Two-sided paired t-test for comparing methods (3 seeds)
- **Effect Size**: Cohen's d for practical significance
- **Multiple Comparisons**: Bonferroni correction for 4+ comparisons
- **Confidence Intervals**: 95% CI for all reported metrics

## Expected Outcomes

### If hypothesis is supported:
- MS-HMS (3-level) achieves 3-5% higher ACC than CLS-ER (2-level)
- MS-HMS shows BWT closer to 0 (less forgetting)
- Improvement is statistically significant (p < 0.05)
- Effect size d > 0.5 (medium to large effect)

### If hypothesis is refuted:
- No significant difference between 2-level and 3-level
- Additional complexity not justified by performance gains
- Diminishing returns from additional memory levels

## Timeline and Milestones

| Phase | Task | Duration |
|-------|------|----------|
| 1 | Environment setup | DONE |
| 2 | Implement baselines | 30 min |
| 3 | Implement MS-HMS | 45 min |
| 4 | Split-MNIST experiments | 30 min |
| 5 | Split-CIFAR-10 experiments | 45 min |
| 6 | Analysis & visualization | 30 min |
| 7 | Documentation | 30 min |
| **Total** | | **~4 hours** |

## Potential Challenges

1. **Training instability**: Multiple EMA models may interact unpredictably
   - Mitigation: Careful learning rate tuning, gradient clipping

2. **Memory overhead**: 3 models vs 2 models
   - Mitigation: Document memory usage, discuss efficiency trade-off

3. **Hyperparameter sensitivity**: EMA decay rates, update frequencies
   - Mitigation: Grid search on small scale, sensitivity analysis

4. **Limited computational time**: May not finish all experiments
   - Mitigation: Prioritize Split-MNIST, document partial results

## Success Criteria

| Criterion | Threshold | Priority |
|-----------|-----------|----------|
| MS-HMS ACC > CLS-ER ACC | +3% | High |
| Statistical significance | p < 0.05 | High |
| MS-HMS BWT > CLS-ER BWT | Improvement | Medium |
| Complete 3+ runs per method | 3 seeds | High |
| Working code with documentation | Complete | High |

## Implementation Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    MS-HMS Architecture                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Input ────► Fast Memory ────► Predictions                  │
│              (updates every batch)                          │
│                    │                                        │
│                    ▼ EMA (every N batches)                  │
│              Medium Memory ────► Predictions                │
│              (τ_m ~ 0.95)                                   │
│                    │                                        │
│                    ▼ EMA (every M batches)                  │
│              Slow Memory ────► Predictions                  │
│              (τ_s ~ 0.999)                                  │
│                                                             │
│  Loss = CE(fast) + α*KL(fast||medium) + β*KL(fast||slow)   │
│                                                             │
│  Replay Buffer: Samples from all previous tasks            │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Key Configuration Parameters

```python
config = {
    # Memory update frequencies
    'fast_lr': 0.001,           # Fast memory learning rate
    'medium_ema': 0.95,         # Medium memory EMA decay
    'slow_ema': 0.999,          # Slow memory EMA decay
    'medium_update_freq': 10,   # Update medium every N batches
    'slow_update_freq': 50,     # Update slow every M batches

    # Loss weights
    'alpha': 0.5,               # Medium memory distillation weight
    'beta': 0.5,                # Slow memory distillation weight

    # Replay buffer
    'buffer_size': 500,         # Experience replay buffer size
    'batch_size': 32,           # Training batch size

    # Training
    'epochs_per_task': 5,       # Split-MNIST
    'seeds': [42, 123, 456],    # Random seeds for reproducibility
}
```

## Resource Requirements

- **GPU Memory**: ~4GB (3 ResNet-18 models for CIFAR-10)
- **Disk Space**: ~500MB for saved models and results
- **Time**: ~4 hours total
