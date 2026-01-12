# Multi-Scale Nested Learning for Hierarchical Memory Systems

Research project investigating whether hierarchically nesting memory systems with different temporal granularities (short-, medium-, and long-term) can reduce catastrophic forgetting in continual learning tasks.

## Key Findings

- **CLS-ER (2-level) achieves 96.67% accuracy** on Split-MNIST with only 3.49% forgetting
- **MS-HMS (3-level) achieves 95.84% accuracy** - adding a third memory level did not improve performance
- **Simple Replay achieves 94.12% accuracy** - hierarchical methods provide ~2.5% improvement over replay
- **CIFAR-10 challenges**: Distillation-based methods need architecture-specific tuning for ResNet
- **Two temporal scales are sufficient** for simple benchmarks; more scales add complexity without benefits

## Results Summary

| Method | Split-MNIST ACC | Split-MNIST BWT | Split-CIFAR-10 ACC |
|--------|-----------------|-----------------|-------------------|
| CLS-ER (2-level) | **96.67 ± 0.16%** | **-3.49 ± 0.27%** | 10.00% |
| MS-HMS (3-level) | 95.84 ± 0.47% | -4.99 ± 0.58% | 8.86% |
| Replay | 94.12 ± 0.47% | -7.07 ± 0.62% | **38.99 ± 3.76%** |
| EWC | 16.74 ± 4.51% | -83.38% | 18.83% |
| Naive | 16.67 ± 4.59% | -87.69% | 19.20% |

## How to Reproduce

### Environment Setup

```bash
# Create virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv add torch torchvision numpy pandas matplotlib seaborn scikit-learn tqdm datasets pillow
```

### Run Experiments

```bash
# Split-MNIST experiments
python src/run_experiments.py --dataset split_mnist --seeds 42 123 456 --epochs 5

# Split-CIFAR-10 experiments
python src/run_experiments.py --dataset split_cifar10 --seeds 42 123 456 --epochs 10
```

### Generate Visualizations

```bash
python src/analysis/visualize.py
```

## File Structure

```
.
├── REPORT.md                 # Comprehensive research report
├── README.md                 # This file
├── planning.md               # Experimental design document
├── literature_review.md      # Background literature synthesis
├── resources.md              # Resource catalog
├── pyproject.toml            # Project dependencies
├── src/
│   ├── models/
│   │   └── networks.py       # SimpleCNN, ResNet-18
│   ├── data/
│   │   └── datasets.py       # Dataset loaders and splitting
│   ├── training/
│   │   └── strategies.py     # CL strategies (Naive, EWC, Replay, CLS-ER, MS-HMS)
│   ├── utils/
│   │   └── metrics.py        # Evaluation metrics
│   ├── analysis/
│   │   └── visualize.py      # Visualization scripts
│   └── run_experiments.py    # Main experiment runner
├── results/                  # JSON results files
├── figures/                  # Generated plots
├── datasets/                 # Downloaded datasets (not in git)
├── papers/                   # Reference papers
└── code/                     # Cloned baseline repositories
```

## MS-HMS Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    MS-HMS Architecture                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Input ────► Fast Memory ────► Predictions                  │
│              (updates every batch, EMA=0.99)                │
│                    │                                        │
│                    ▼ EMA (every 5 batches)                  │
│              Medium Memory ────► Predictions                │
│              (τ = 0.995)                                    │
│                    │                                        │
│                    ▼ EMA (every 20 batches)                 │
│              Slow Memory ────► Predictions                  │
│              (τ = 0.999)                                    │
│                                                             │
│  Loss = CE(fast) + α*KL(fast||medium) + β*KL(fast||slow)   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Citation

If you use this code, please cite:

```bibtex
@misc{mshms2026,
  title={Multi-Scale Nested Learning for Hierarchical Memory Systems in Continual Learning},
  year={2026},
  note={Research project investigating multi-scale temporal hierarchies for continual learning}
}
```

## License

MIT License
