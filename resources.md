# Resources Catalog

This document catalogs all resources gathered for the Multi-Scale Nested Learning research project on hierarchical memory systems in continual learning.

---

## Summary

| Resource Type | Count | Total Size |
|---------------|-------|------------|
| Papers (PDFs) | 9 | ~18 MB |
| Datasets | 3 | ~278 MB |
| Code Repositories | 4 | ~33 MB |

---

## Papers

Total papers downloaded: **9**

| # | Title | Authors | Year | File | Key Contribution |
|---|-------|---------|------|------|------------------|
| 1 | Nested Learning: The Illusion of Deep Learning Architecture | Behrouz et al. | 2025 | papers/2512.24695_nested_learning.pdf | Continuum Memory System, HOPE architecture |
| 2 | CLS: Pattern Separation and Completion for CL | Jun et al. | 2025 | papers/2507.11393_cls_pattern_separation.pdf | VAE+MHN for pattern separation/completion |
| 3 | Learning Fast, Learning Slow (CLS-ER) | Arani et al. | 2022 | papers/2201.12604_learning_fast_slow.pdf | Dual semantic memory via EMA |
| 4 | Theories of Synaptic Memory Consolidation | - | 2024 | papers/2405.16922_synaptic_memory_consolidation.pdf | Memory consolidation theory |
| 5 | Experience Replay for Continual Learning | Rolnick et al. | 2019 | papers/1811.11682_experience_replay_cl.pdf | CLEAR method |
| 6 | Overcoming Catastrophic Forgetting (EWC) | Kirkpatrick et al. | 2017 | papers/1612.00796_ewc.pdf | Elastic Weight Consolidation |
| 7 | Continual Lifelong Learning: A Review | Parisi et al. | 2018 | papers/1802.07569_lifelong_learning_review.pdf | Comprehensive CL review |
| 8 | Adaptive Memory Replay | - | 2024 | papers/2404.12526_adaptive_memory_replay.pdf | Multi-armed bandit replay |
| 9 | CL and Catastrophic Forgetting Survey | - | 2024 | papers/2403.05175_cl_catastrophic_forgetting.pdf | Recent survey |

See [papers/README.md](papers/README.md) for detailed descriptions.

---

## Datasets

Total datasets downloaded: **3**

| Dataset | Source | Train Size | Test Size | Image Size | Location | Notes |
|---------|--------|------------|-----------|------------|----------|-------|
| MNIST | HuggingFace `ylecun/mnist` | 60,000 | 10,000 | 28x28 | datasets/mnist/ | Split into 5 tasks for Split-MNIST |
| CIFAR-10 | HuggingFace `uoft-cs/cifar10` | 50,000 | 10,000 | 32x32 | datasets/cifar10/ | Split into 5 tasks for Split-CIFAR-10 |
| CIFAR-100 | HuggingFace `uoft-cs/cifar100` | 50,000 | 10,000 | 32x32 | datasets/cifar100/ | Split into 10-20 tasks |

**Data files are NOT committed to git.** See [datasets/README.md](datasets/README.md) for download instructions.

### Quick Download
```bash
python datasets/download.py
```

---

## Code Repositories

Total repositories cloned: **4**

| Repository | URL | Purpose | Location | Key Files |
|------------|-----|---------|----------|-----------|
| Avalanche | github.com/ContinualAI/avalanche | CL framework, benchmarks, baselines | code/avalanche/ | benchmarks/, training/plugins/ |
| CLS-ER | github.com/NeurAI-Lab/CLS-ER | Dual-memory CL (ICLR 2022) | code/CLS-ER/ | main.py, models/ |
| Continual Learning Methods | github.com/GMvandeVen/continual-learning | EWC, SI, replay methods | code/continual-learning-methods/ | main.py, compare.py |
| CL Baselines | github.com/ContinualAI/continual-learning-baselines | Avalanche-based baselines | code/continual-learning-baselines/ | experiments/ |

See [code/README.md](code/README.md) for detailed descriptions.

---

## Resource Gathering Notes

### Search Strategy

1. **Literature Search**:
   - Primary sources: arXiv, Semantic Scholar, Papers with Code
   - Keywords: "nested learning", "hierarchical memory", "continual learning", "catastrophic forgetting", "complementary learning systems"
   - Focus: 2023-2025 for state-of-the-art, 2017-2019 for foundations

2. **Dataset Search**:
   - Source: HuggingFace Datasets
   - Criteria: Standard CL benchmarks, PyTorch compatible

3. **Code Search**:
   - Source: GitHub, Papers with Code
   - Criteria: Active maintenance, PyTorch, documented

### Selection Criteria

**Papers**:
- Directly relevant to multi-scale/hierarchical memory
- Foundational CL methods (baselines)
- Recent surveys for context

**Datasets**:
- Standard CL benchmarks (for comparison)
- Multiple difficulty levels
- Well-documented

**Code**:
- Official implementations when available
- Comprehensive frameworks (Avalanche)
- Active community

### Challenges Encountered

1. **Nested Learning paper**: Recent (Dec 2025), limited follow-up work yet
2. **CLS-ER code**: Required specific PyTorch versions
3. **Dataset sizes**: Managed with .gitignore to exclude large files

### Gaps and Workarounds

1. **No direct multi-scale (3+ level) implementation found**
   - Workaround: CLS-ER provides 2-level foundation to extend

2. **Nested Learning code not publicly available**
   - Workaround: Use concepts with existing frameworks

---

## Recommendations for Experiment Design

### 1. Primary Dataset(s)

**Recommended**: Split-MNIST (for development), Split-CIFAR-10 (for evaluation)

**Rationale**:
- Standard benchmarks with established baselines
- Avalanche provides standardized implementations
- Reasonable training time for rapid iteration

### 2. Baseline Methods

| Method | Purpose | Source |
|--------|---------|--------|
| Naive | Lower bound (catastrophic forgetting) | Avalanche |
| Joint | Upper bound (no forgetting) | Avalanche |
| EWC | Regularization baseline | Avalanche |
| Replay (ER) | Simple replay baseline | Avalanche |
| CLS-ER | SOTA dual-memory | code/CLS-ER |
| DER++ | Strong replay baseline | Avalanche |

### 3. Evaluation Metrics

- **Average Accuracy (ACC)**: Primary metric
- **Backward Transfer (BWT)**: Forgetting measure
- **Forward Transfer (FWT)**: Zero-shot generalization
- **Per-task accuracy curves**: Detailed analysis

### 4. Code to Adapt/Reuse

1. **Avalanche benchmarks** for standardized data loading
2. **CLS-ER architecture** as foundation for 3-level hierarchy
3. **GMvandeVen repo** for method comparison

### 5. Proposed Experiment Structure

```
experiments/
├── baselines/           # Run standard baselines
│   ├── naive.py
│   ├── ewc.py
│   ├── replay.py
│   └── cls_er.py
├── hierarchical/        # Multi-scale memory experiments
│   ├── two_level.py     # Replicate CLS-ER
│   ├── three_level.py   # Add medium-term memory
│   └── continuum.py     # Continuous spectrum (NL-inspired)
└── analysis/            # Analysis scripts
    ├── forgetting.py
    ├── memory_usage.py
    └── visualize.py
```

---

## File Structure

```
multi-scale-nested-claude/
├── papers/                          # Downloaded PDFs
│   ├── README.md
│   ├── 2512.24695_nested_learning.pdf
│   ├── 2507.11393_cls_pattern_separation.pdf
│   ├── 2201.12604_learning_fast_slow.pdf
│   ├── 2405.16922_synaptic_memory_consolidation.pdf
│   ├── 1811.11682_experience_replay_cl.pdf
│   ├── 1612.00796_ewc.pdf
│   ├── 1802.07569_lifelong_learning_review.pdf
│   ├── 2404.12526_adaptive_memory_replay.pdf
│   └── 2403.05175_cl_catastrophic_forgetting.pdf
├── datasets/                        # Downloaded datasets
│   ├── README.md
│   ├── .gitignore
│   ├── download.py
│   ├── mnist/
│   ├── cifar10/
│   ├── cifar100/
│   └── samples/
├── code/                            # Cloned repositories
│   ├── README.md
│   ├── avalanche/
│   ├── CLS-ER/
│   ├── continual-learning-methods/
│   └── continual-learning-baselines/
├── literature_review.md             # Comprehensive synthesis
├── resources.md                     # This file
└── .resource_finder_complete        # Completion marker
```
