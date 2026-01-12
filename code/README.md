# Cloned Repositories

Code repositories relevant to multi-scale nested learning for hierarchical memory systems in continual learning.

## Repository 1: Avalanche

- **URL**: https://github.com/ContinualAI/avalanche
- **Purpose**: End-to-end continual learning library with benchmarks and algorithms
- **Location**: `code/avalanche/`
- **License**: MIT

### Key Features
- Comprehensive CL benchmarks (Split-MNIST, Split-CIFAR, Permuted-MNIST, etc.)
- Pre-implemented strategies: EWC, SI, GEM, A-GEM, LwF, iCaRL, GDumb
- Easy-to-use training plugins and logging
- Native PyTorch integration

### Installation
```bash
pip install avalanche-lib
```

### Quick Start
```python
from avalanche.benchmarks.classic import SplitMNIST
from avalanche.training import Naive, EWC
from avalanche.models import SimpleMLP
from avalanche.evaluation.metrics import accuracy_metrics, forgetting_metrics

# Create benchmark
benchmark = SplitMNIST(n_experiences=5, seed=42)

# Create model and strategy
model = SimpleMLP(num_classes=10)
strategy = EWC(model, optimizer, criterion, ewc_lambda=0.4)

# Train
for experience in benchmark.train_stream:
    strategy.train(experience)
    strategy.eval(benchmark.test_stream)
```

### Key Files
- `avalanche/benchmarks/` - Benchmark definitions
- `avalanche/training/plugins/` - Strategy implementations (EWC, etc.)
- `avalanche/models/` - Pre-built model architectures
- `examples/` - Example scripts

---

## Repository 2: CLS-ER

- **URL**: https://github.com/NeurAI-Lab/CLS-ER
- **Purpose**: Complementary Learning System Experience Replay (ICLR 2022)
- **Location**: `code/CLS-ER/`
- **Paper**: "Learning Fast, Learning Slow" (arXiv:2201.12604)

### Description
Novel dual-memory experience replay method maintaining short-term and long-term semantic memories that interact with episodic memory. Achieves SOTA on CL benchmarks without task boundaries.

### Key Features
- Short-term and long-term semantic memory via EMA of model weights
- Works without task boundaries (general continual learning)
- Effective on challenging settings

### Key Files
- `models/` - Model architectures
- `utils/` - Utilities and data loaders
- `main.py` - Main training script

### Running Experiments
```bash
python main.py --dataset cifar10 --model resnet18 --buffer_size 500
```

---

## Repository 3: Continual Learning Methods

- **URL**: https://github.com/GMvandeVen/continual-learning
- **Purpose**: PyTorch implementations of multiple CL methods
- **Location**: `code/continual-learning-methods/`

### Implemented Methods
1. **Regularization-based**:
   - EWC (Elastic Weight Consolidation)
   - SI (Synaptic Intelligence)
   - XdG (Context-dependent Gating)

2. **Replay-based**:
   - ER (Experience Replay)
   - A-GEM (Averaged GEM)
   - DGR (Deep Generative Replay)
   - BI-R (Brain-Inspired Replay)
   - iCaRL

3. **Other**:
   - LwF (Learning without Forgetting)
   - FROMP (Functional Regularization of Memorable Past)
   - Generative Classifier

### Scenarios Supported
- Task-IL: Task identity provided at test time
- Domain-IL: Domain shifts without new classes
- Class-IL: New classes added incrementally

### Key Files
- `main.py` - Main training script
- `compare.py` - Compare methods
- `models/` - Model definitions
- `data/` - Data loading utilities

---

## Repository 4: Continual Learning Baselines

- **URL**: https://github.com/ContinualAI/continual-learning-baselines
- **Purpose**: Avalanche-based implementations of popular CL papers
- **Location**: `code/continual-learning-baselines/`

### Description
This project provides examples with popular continual learning strategies and baselines using Avalanche. Allows easy reproduction of results from original papers.

### Implemented Strategies
- EWC, SI (Regularization)
- GEM, A-GEM (Gradient-based)
- LwF (Distillation)
- iCaRL, GDumb (Replay)

### Key Files
- `experiments/` - Experiment configurations
- `strategies/` - Strategy implementations

---

## Usage Recommendations

### For Experiments

1. **Quick Prototyping**: Use Avalanche
   - Standardized benchmarks
   - Easy strategy comparison
   - Built-in logging and metrics

2. **CLS-Based Methods**: Use CLS-ER
   - Implements the "Learning Fast, Learning Slow" approach
   - Dual-memory architecture
   - Good baseline for hierarchical memory research

3. **Method Comparison**: Use continual-learning-methods
   - Many methods in one codebase
   - Consistent evaluation
   - Good for ablations

### Integration with Research

For implementing multi-scale nested learning:

1. **Extend Avalanche plugins** for new memory management strategies
2. **Use CLS-ER as baseline** for dual-memory approaches
3. **Add new hierarchical memory layers** to existing architectures

### Dependencies

All repositories require:
- Python 3.8+
- PyTorch 1.10+
- torchvision

```bash
pip install torch torchvision avalanche-lib
```
