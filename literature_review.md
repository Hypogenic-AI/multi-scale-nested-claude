# Literature Review: Multi-Scale Nested Learning for Hierarchical Memory Systems in Continual Learning

## Executive Summary

This literature review examines the research landscape for hierarchically nesting memory systems with different temporal granularities (short-, medium-, and long-term) to reduce catastrophic forgetting in continual learning. The hypothesis under investigation is that such multi-scale memory architectures will outperform conventional single-scale memory systems.

**Key Finding**: Recent work, particularly Google's Nested Learning (NeurIPS 2025), directly validates this hypothesis by introducing a "Continuum Memory System" that generalizes binary short/long-term memory into a spectrum of update frequencies, achieving state-of-the-art results on continual learning benchmarks.

---

## 1. Research Area Overview

### 1.1 The Continual Learning Problem

Continual learning (also called lifelong learning or incremental learning) addresses how neural networks can learn from non-stationary data streams while retaining previously acquired knowledge. The central challenge is **catastrophic forgetting**: when learning new tasks, neural networks tend to overwrite weights important for old tasks, causing dramatic performance degradation.

### 1.2 Biological Inspiration

The human brain excels at continual learning through:
- **Neuroplasticity**: The brain's capacity to reorganize itself in response to new experiences
- **Neural oscillations**: Multi-timescale processing at different frequencies (gamma: 30-150Hz for sensory, theta: 4-8Hz for memory consolidation)
- **Memory consolidation**: Two-stage process involving rapid hippocampal encoding and slow neocortical integration
- **Complementary Learning Systems (CLS)**: Hippocampus for fast episodic learning, neocortex for slow structured learning

---

## 2. Key Papers and Findings

### 2.1 Nested Learning: The Illusion of Deep Learning Architecture (Behrouz et al., NeurIPS 2025)

**Core Contribution**: Introduces Nested Learning (NL), a paradigm representing ML models as nested, multi-level optimization problems with different "context flows" and update frequencies.

**Key Concepts**:
1. **Continuum Memory System (CMS)**: Generalizes short/long-term memory into a spectrum where different components update at different frequencies
   - Fast-updating components: Rapid adaptation, short retention
   - Slow-updating components: Stable knowledge, long retention

2. **Self-Modifying Learning Module**: A sequence model that learns how to modify itself by learning its own update algorithm

3. **HOPE Architecture**: Combines CMS with self-referential modifications
   - Outperforms Titans, Samba, and standard Transformers
   - Better long-context performance (Needle-in-Haystack tasks)
   - 57.23% vs 52.25% accuracy on reasoning benchmarks

**Relevance**: Directly validates our research hypothesis. CMS is exactly the multi-scale temporal hierarchy we're investigating.

### 2.2 Complementary Learning Systems for Continual Learning

#### 2.2.1 Pattern Separation and Completion (Jun et al., 2025)

**Approach**: VAE (pattern completion) + Modern Hopfield Network (pattern separation)

**Results**:
- ~90% accuracy on Split-MNIST
- VAE latent space shows pattern completion (similar representations for same class)
- MHN shows pattern separation (distinct representations preventing interference)

**Key Insight**: Functional separation of memory roles is crucial - one system for encoding distinct memories, another for generalization.

#### 2.2.2 Learning Fast, Learning Slow: CLS-ER (Arani et al., ICLR 2022)

**Approach**: Dual semantic memory via EMA of model weights
- **Plastic Model**: Fast-updating, adapts quickly to new tasks
- **Stable Model**: Slow-updating, retains old knowledge
- Both interact with episodic memory buffer

**Results**: State-of-the-art on Split-CIFAR-10, Split-CIFAR-100, Tiny-ImageNet
- Works without task boundaries (general continual learning)

**Key Insight**: Exponential moving average provides a computationally efficient way to implement multi-timescale learning.

### 2.3 Experience Replay Methods

#### 2.3.1 CLEAR: Continual Learning with Experience and Replay (Rolnick et al., NeurIPS 2019)

**Approach**: Mix on-policy learning (plasticity) with off-policy replay (stability) + behavioral cloning

**Results**: Outperforms EWC and Progress&Compress, nearly eliminates catastrophic forgetting

**Key Features**:
- No task information required
- Simple and effective
- Combines multiple memory mechanisms

#### 2.3.2 Adaptive Memory Replay (2024)

**Approach**: Memory replay as multi-armed bandit problem
- Adaptive buffer that changes during training
- Sample selection based on learning dynamics

**Key Insight**: Static memory buffers are suboptimal; adaptive selection improves performance.

### 2.4 Foundational Methods

#### 2.4.1 Elastic Weight Consolidation (Kirkpatrick et al., 2017)

**Approach**: Protect important weights using Fisher information matrix

**Mechanism**:
```
L(θ) = L_B(θ) + (λ/2) * Σ_i F_i * (θ_i - θ*_A,i)²
```

**Results**: Reduces forgetting from ~90% to ~25% on Permuted MNIST

**Limitations**:
- Requires task boundaries
- Fisher information accumulates, limiting plasticity
- Doesn't scale well to many tasks

#### 2.4.2 Progressive Neural Networks (Rusu et al., 2016)

**Approach**: Add new network columns for new tasks, freeze old columns

**Key Trade-off**: No forgetting but model size grows linearly with tasks

---

## 3. Common Methodologies

### 3.1 Three Main Approaches

| Approach | Description | Examples | Trade-offs |
|----------|-------------|----------|------------|
| **Regularization** | Protect important weights | EWC, SI, MAS | Low memory, limits plasticity |
| **Replay** | Store and replay old samples | ER, DER++, A-GEM | Effective, requires buffer |
| **Architecture** | Dedicate parameters per task | Progressive Nets, PackNet | No forgetting, scales poorly |

### 3.2 Hierarchical Memory in Literature

Most works use **two-level** memory (short/long):
- CLS-ER: Plastic + Stable models
- VAE+MHN: Hippocampus + Neocortex simulation
- Nested Learning: Generalizes to **continuous spectrum**

### 3.3 Multi-Scale Update Mechanisms

| Method | Update Scales | Mechanism |
|--------|---------------|-----------|
| Standard Training | 1 (per-batch) | SGD/Adam |
| EMA Teachers | 2 (fast/slow) | Exponential moving average |
| Nested Learning CMS | N (spectrum) | Multi-frequency optimization |
| Brain Oscillations | 5+ | Gamma, Beta, Alpha, Theta, Delta |

---

## 4. Standard Baselines

For any continual learning experiment, compare against:

1. **Lower Bound**: Sequential fine-tuning (catastrophic forgetting)
2. **Upper Bound**: Joint training on all tasks simultaneously
3. **Simple Replay**: Random experience replay with small buffer
4. **EWC**: Regularization baseline
5. **GEM/A-GEM**: Gradient-based constraint methods
6. **DER++**: Strong replay baseline with logit distillation

---

## 5. Evaluation Metrics

### 5.1 Primary Metrics

1. **Average Accuracy (ACC)**:
   ```
   ACC = (1/T) * Σ_t A_{T,t}
   ```
   Where A_{T,t} is accuracy on task t after training on all T tasks

2. **Backward Transfer (BWT)**:
   ```
   BWT = (1/(T-1)) * Σ_t (A_{T,t} - A_{t,t})
   ```
   Negative BWT indicates forgetting

3. **Forward Transfer (FWT)**:
   ```
   FWT = (1/(T-1)) * Σ_t (A_{t-1,t} - baseline_t)
   ```

### 5.2 Forgetting Measure
```
FM = (1/(T-1)) * Σ_t (max_k(A_{k,t}) - A_{T,t})
```

---

## 6. Datasets in the Literature

### 6.1 Standard Benchmarks (by difficulty)

| Dataset | Tasks | Classes/Task | Difficulty | Notes |
|---------|-------|--------------|------------|-------|
| Permuted MNIST | 10 | 10 | Easy | High inter-task similarity |
| Rotated MNIST | 10 | 10 | Easy | Rotation transformations |
| Split-MNIST | 5 | 2 | Medium | Standard CL benchmark |
| Split-CIFAR-10 | 5 | 2 | Hard | RGB images |
| Split-CIFAR-100 | 10-20 | 5-10 | Very Hard | Many fine-grained classes |
| Tiny-ImageNet | 20 | 10 | Very Hard | 200 classes total |

### 6.2 Realistic Benchmarks

- **CLEAR**: Real-world imagery with temporal evolution (2004-2014)
- **CORe50**: Object recognition with different scenarios (NI, NC, NIC)

---

## 7. Gaps and Opportunities

### 7.1 Identified Gaps

1. **Limited temporal scales**: Most methods use only 2 levels (fast/slow), while brain uses 5+ frequency bands

2. **Fixed update frequencies**: Update rates are typically hyperparameters, not learned

3. **No cross-scale communication**: Memory systems often operate independently

4. **Task-dependent evaluation**: Most benchmarks have clear task boundaries, unlike real-world

### 7.2 Research Opportunities

1. **Continuous spectrum of memory** (as in Nested Learning's CMS)
   - Learn optimal update frequencies
   - Allow dynamic adjustment during training

2. **Hierarchical memory consolidation**
   - Fast → Medium → Slow knowledge transfer
   - Sleep-like offline consolidation phases

3. **Adaptive memory allocation**
   - Allocate more capacity to complex/important information
   - Dynamic pruning of consolidated memories

---

## 8. Recommendations for Experiments

### 8.1 Recommended Datasets

**Primary**: Split-MNIST and Split-CIFAR-10
- Well-established benchmarks
- Easy comparison with literature
- Avalanche provides standardized implementations

**Secondary**: Split-CIFAR-100
- More challenging
- Better differentiates methods

### 8.2 Recommended Baselines

1. **Naive**: Fine-tuning without CL method
2. **Replay**: Simple experience replay (buffer=500)
3. **EWC**: Standard regularization baseline
4. **CLS-ER**: State-of-the-art dual-memory method
5. **DER++**: Strong replay with distillation

### 8.3 Recommended Metrics

- Average Accuracy (ACC)
- Backward Transfer (BWT)
- Forgetting Measure (FM)
- Forward Transfer (FWT) if relevant

### 8.4 Implementation Strategy

1. **Start with Avalanche framework** for standardized benchmarks
2. **Extend CLS-ER architecture** to add third (medium-term) memory
3. **Implement CMS-like spectrum** for continuous temporal granularity
4. **Compare update frequency strategies**:
   - Fixed frequencies (hyperparameter)
   - Learned frequencies (meta-learning)
   - Adaptive frequencies (attention-based)

---

## 9. Key Takeaways

1. **Multi-scale memory is the future**: The Nested Learning CMS approach directly validates our hypothesis

2. **Two levels are not enough**: Brain uses 5+ frequency bands; current methods use only 2

3. **CLS provides strong foundation**: Dual-memory (hippocampus/neocortex) gives biological grounding

4. **Replay is powerful but incomplete**: Combining replay with regularization and architecture changes is most effective

5. **Evaluation needs improvement**: Task-free, continuous evaluation is more realistic

---

## References

1. Behrouz et al. (2025). "Nested Learning: The Illusion of Deep Learning Architecture." NeurIPS 2025.
2. Jun et al. (2025). "A Neural Network Model of Complementary Learning Systems." arXiv:2507.11393.
3. Arani et al. (2022). "Learning Fast, Learning Slow." ICLR 2022.
4. Rolnick et al. (2019). "Experience Replay for Continual Learning." NeurIPS 2019.
5. Kirkpatrick et al. (2017). "Overcoming Catastrophic Forgetting in Neural Networks." PNAS.
6. Parisi et al. (2019). "Continual Lifelong Learning with Neural Networks: A Review." Neural Networks.
