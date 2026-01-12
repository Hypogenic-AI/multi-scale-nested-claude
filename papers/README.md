# Downloaded Papers

A collection of papers relevant to multi-scale nested learning for hierarchical memory systems in continual learning.

## Core Papers

### 1. Nested Learning: The Illusion of Deep Learning Architecture
- **File**: [2512.24695_nested_learning.pdf](2512.24695_nested_learning.pdf)
- **Authors**: Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, Vahab Mirrokni (Google Research)
- **Year**: 2025 (NeurIPS 2025)
- **arXiv**: https://arxiv.org/abs/2512.24695
- **Why relevant**: This is the foundational paper introducing Nested Learning (NL) paradigm which directly addresses our research hypothesis. It presents:
  - Continuum Memory System (CMS) that generalizes short-term/long-term memory into a spectrum
  - Multi-scale update frequencies for different memory components
  - HOPE architecture achieving SOTA on continual learning, long-context tasks
  - Self-modifying learning modules that learn their own update algorithms

### 2. A Neural Network Model of Complementary Learning Systems
- **File**: [2507.11393_cls_pattern_separation.pdf](2507.11393_cls_pattern_separation.pdf)
- **Authors**: James P Jun, Vijay Marupudi, Raj Sanjay Shah, Sashank Varma (Georgia Tech)
- **Year**: 2025
- **arXiv**: https://arxiv.org/abs/2507.11393
- **Why relevant**: Implements CLS theory with VAE (pattern completion) + Modern Hopfield Network (pattern separation). Achieves ~90% on Split-MNIST with biologically-plausible architecture.

### 3. Learning Fast, Learning Slow: CLS-Based Continual Learning
- **File**: [2201.12604_learning_fast_slow.pdf](2201.12604_learning_fast_slow.pdf)
- **Authors**: Elahe Arani, Fahad Sarfraz, Bahram Zonooz (NavInfo Europe)
- **Year**: 2022 (ICLR 2022)
- **arXiv**: https://arxiv.org/abs/2201.12604
- **Code**: https://github.com/NeurAI-Lab/CLS-ER
- **Why relevant**: Proposes CLS-ER with short-term and long-term semantic memories using EMA of model weights. Achieves SOTA on CL benchmarks without task boundaries.

### 4. Theories of Synaptic Memory Consolidation
- **File**: [2405.16922_synaptic_memory_consolidation.pdf](2405.16922_synaptic_memory_consolidation.pdf)
- **Year**: 2024
- **arXiv**: https://arxiv.org/abs/2405.16922
- **Why relevant**: Comprehensive theoretical framework for memory consolidation mechanisms, synaptic plasticity, and continual learning connections.

## Foundational Papers

### 5. Experience Replay for Continual Learning (CLEAR)
- **File**: [1811.11682_experience_replay_cl.pdf](1811.11682_experience_replay_cl.pdf)
- **Authors**: David Rolnick, Arun Ahuja, Jonathan Schwarz, Timothy Lillicrap, Greg Wayne (DeepMind)
- **Year**: 2019 (NeurIPS 2019)
- **arXiv**: https://arxiv.org/abs/1811.11682
- **Why relevant**: Foundational paper on experience replay in CL. Shows replay + behavioral cloning outperforms EWC and Progress&Compress.

### 6. Overcoming Catastrophic Forgetting (EWC)
- **File**: [1612.00796_ewc.pdf](1612.00796_ewc.pdf)
- **Authors**: James Kirkpatrick et al. (DeepMind)
- **Year**: 2017
- **arXiv**: https://arxiv.org/abs/1612.00796
- **Why relevant**: Seminal paper introducing Elastic Weight Consolidation. Key baseline for any continual learning work.

### 7. Continual Lifelong Learning with Neural Networks: A Review
- **File**: [1802.07569_lifelong_learning_review.pdf](1802.07569_lifelong_learning_review.pdf)
- **Year**: 2018
- **arXiv**: https://arxiv.org/abs/1802.07569
- **Why relevant**: Comprehensive review covering structural plasticity, memory replay, curriculum learning, and CLS in biological and artificial systems.

## Recent Methods

### 8. Adaptive Memory Replay for Continual Learning
- **File**: [2404.12526_adaptive_memory_replay.pdf](2404.12526_adaptive_memory_replay.pdf)
- **Year**: 2024
- **arXiv**: https://arxiv.org/abs/2404.12526
- **Why relevant**: Novel approach treating memory replay as multi-armed bandit problem. Adaptive buffer selection.

### 9. Continual Learning and Catastrophic Forgetting (Survey)
- **File**: [2403.05175_cl_catastrophic_forgetting.pdf](2403.05175_cl_catastrophic_forgetting.pdf)
- **Year**: 2024
- **arXiv**: https://arxiv.org/abs/2403.05175
- **Why relevant**: Recent comprehensive survey on continual learning approaches and catastrophic forgetting mitigation.

## Summary Statistics

- **Total Papers**: 9
- **Year Range**: 2017-2025
- **Key Venues**: NeurIPS, ICLR, arXiv
- **Primary Focus**: Hierarchical memory systems, multi-scale learning, CLS theory, experience replay
