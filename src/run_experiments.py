"""
Main experiment runner for Multi-Scale Nested Learning research.
Runs all strategies (Naive, EWC, Replay, CLS-ER, MS-HMS) on Split-MNIST and Split-CIFAR-10.
"""

import os
import sys
import json
import random
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from models.networks import get_model
from data.datasets import get_dataloaders
from training.strategies import get_strategy
from utils.metrics import compute_all_metrics, print_metrics, format_accuracy_matrix


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def run_single_experiment(
    strategy_name: str,
    dataset_name: str,
    seed: int,
    num_tasks: int = 5,
    epochs_per_task: int = 5,
    batch_size: int = 32,
    lr: float = 0.001,
    device: str = 'cuda',
    verbose: bool = True,
    **strategy_kwargs
):
    """
    Run a single continual learning experiment.

    Args:
        strategy_name: Name of the CL strategy
        dataset_name: Dataset to use ('split_mnist' or 'split_cifar10')
        seed: Random seed
        num_tasks: Number of tasks
        epochs_per_task: Training epochs per task
        batch_size: Batch size
        lr: Learning rate
        device: Device to use
        verbose: Print progress
        **strategy_kwargs: Additional arguments for the strategy

    Returns:
        Dictionary with results
    """
    set_seed(seed)

    # Get data
    train_loaders, test_loaders, classes_per_task = get_dataloaders(
        dataset_name, num_tasks=num_tasks, batch_size=batch_size
    )

    # Get model
    model = get_model(dataset_name, num_classes=10)

    # Get optimizer
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Get strategy
    strategy = get_strategy(strategy_name, model, optimizer, device, **strategy_kwargs)

    # Track accuracy on all tasks after training on each task
    # accuracy_matrix[i, j] = accuracy on task j after training on task i
    accuracy_matrix = np.zeros((num_tasks, num_tasks))

    # Training history
    training_history = []

    if verbose:
        print(f"\n{'='*60}")
        print(f"Strategy: {strategy_name.upper()}, Dataset: {dataset_name}")
        print(f"Seed: {seed}, Tasks: {num_tasks}, Epochs/task: {epochs_per_task}")
        print(f"{'='*60}")

    for task_id in range(num_tasks):
        if verbose:
            print(f"\n--- Training on Task {task_id} (classes {classes_per_task[task_id]}) ---")

        strategy.before_task(task_id)

        # Train on current task
        for epoch in range(epochs_per_task):
            train_loss, train_acc = strategy.train_epoch(train_loaders[task_id])
            if verbose and (epoch == 0 or epoch == epochs_per_task - 1):
                print(f"  Epoch {epoch+1}/{epochs_per_task}: Loss={train_loss:.4f}, Acc={train_acc*100:.2f}%")

        strategy.after_task(task_id, train_loaders[task_id])

        # Evaluate on all tasks seen so far
        for eval_task_id in range(task_id + 1):
            acc = strategy.evaluate(test_loaders[eval_task_id])
            accuracy_matrix[task_id, eval_task_id] = acc

        if verbose:
            task_accs = [f"T{i}:{accuracy_matrix[task_id, i]*100:.1f}%" for i in range(task_id + 1)]
            print(f"  After T{task_id}: {', '.join(task_accs)}")

        training_history.append({
            'task_id': task_id,
            'accuracies': accuracy_matrix[task_id, :task_id+1].tolist()
        })

    # Compute final metrics
    metrics = compute_all_metrics(accuracy_matrix)

    if verbose:
        print_metrics(metrics, strategy_name)
        print("\nAccuracy Matrix:")
        print(format_accuracy_matrix(accuracy_matrix))

    return {
        'strategy': strategy_name,
        'dataset': dataset_name,
        'seed': seed,
        'accuracy_matrix': accuracy_matrix.tolist(),
        'metrics': metrics,
        'training_history': training_history,
        'config': {
            'num_tasks': num_tasks,
            'epochs_per_task': epochs_per_task,
            'batch_size': batch_size,
            'lr': lr,
            **strategy_kwargs
        }
    }


def run_all_experiments(
    dataset_name: str = 'split_mnist',
    seeds: list = [42, 123, 456],
    num_tasks: int = 5,
    epochs_per_task: int = 5,
    batch_size: int = 32,
    lr: float = 0.001,
    device: str = 'cuda',
    save_dir: str = 'results',
    verbose: bool = True
):
    """
    Run all strategies on a dataset with multiple seeds.

    Returns:
        Dictionary with all results
    """
    os.makedirs(save_dir, exist_ok=True)

    # Strategy configurations
    strategies_config = {
        'naive': {},
        'ewc': {'ewc_lambda': 5000},
        'replay': {'buffer_size': 500, 'replay_batch_size': 32},
        'cls_er': {'buffer_size': 500, 'replay_batch_size': 32, 'stable_ema': 0.999, 'plastic_ema': 0.99, 'alpha': 0.5},
        'ms_hms': {'buffer_size': 500, 'replay_batch_size': 32, 'fast_ema': 0.99, 'medium_ema': 0.995, 'slow_ema': 0.999,
                   'medium_update_freq': 5, 'slow_update_freq': 20, 'alpha_medium': 0.3, 'alpha_slow': 0.3},
    }

    all_results = {}

    for strategy_name, strategy_kwargs in strategies_config.items():
        strategy_results = []

        for seed in seeds:
            print(f"\n{'#'*70}")
            print(f"# Running {strategy_name.upper()} on {dataset_name} with seed={seed}")
            print(f"{'#'*70}")

            result = run_single_experiment(
                strategy_name=strategy_name,
                dataset_name=dataset_name,
                seed=seed,
                num_tasks=num_tasks,
                epochs_per_task=epochs_per_task,
                batch_size=batch_size,
                lr=lr,
                device=device,
                verbose=verbose,
                **strategy_kwargs
            )
            strategy_results.append(result)

        all_results[strategy_name] = strategy_results

    # Compute aggregate statistics
    summary = compute_summary_statistics(all_results)

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(save_dir, f"{dataset_name}_results_{timestamp}.json")

    with open(results_file, 'w') as f:
        json.dump({
            'all_results': all_results,
            'summary': summary,
            'timestamp': timestamp,
            'config': {
                'dataset': dataset_name,
                'seeds': seeds,
                'num_tasks': num_tasks,
                'epochs_per_task': epochs_per_task,
            }
        }, f, indent=2)

    print(f"\nResults saved to: {results_file}")

    return all_results, summary


def compute_summary_statistics(all_results):
    """Compute mean and std for each strategy across seeds."""
    summary = {}

    for strategy_name, results in all_results.items():
        metrics_list = [r['metrics'] for r in results]

        summary[strategy_name] = {
            'average_accuracy': {
                'mean': np.mean([m['average_accuracy'] for m in metrics_list]),
                'std': np.std([m['average_accuracy'] for m in metrics_list])
            },
            'backward_transfer': {
                'mean': np.mean([m['backward_transfer'] for m in metrics_list]),
                'std': np.std([m['backward_transfer'] for m in metrics_list])
            },
            'forward_transfer': {
                'mean': np.mean([m['forward_transfer'] for m in metrics_list]),
                'std': np.std([m['forward_transfer'] for m in metrics_list])
            },
            'forgetting_measure': {
                'mean': np.mean([m['forgetting_measure'] for m in metrics_list]),
                'std': np.std([m['forgetting_measure'] for m in metrics_list])
            }
        }

    return summary


def print_summary_table(summary, dataset_name):
    """Print a formatted summary table."""
    print(f"\n{'='*80}")
    print(f"SUMMARY: {dataset_name.upper()}")
    print(f"{'='*80}")
    print(f"{'Method':<12} {'ACC (%)':<16} {'BWT (%)':<16} {'FM (%)':<16}")
    print(f"{'-'*80}")

    # Sort by average accuracy
    sorted_methods = sorted(summary.keys(),
                           key=lambda x: summary[x]['average_accuracy']['mean'],
                           reverse=True)

    for method in sorted_methods:
        m = summary[method]
        acc = f"{m['average_accuracy']['mean']*100:.2f} +/- {m['average_accuracy']['std']*100:.2f}"
        bwt = f"{m['backward_transfer']['mean']*100:.2f} +/- {m['backward_transfer']['std']*100:.2f}"
        fm = f"{m['forgetting_measure']['mean']*100:.2f} +/- {m['forgetting_measure']['std']*100:.2f}"
        print(f"{method:<12} {acc:<16} {bwt:<16} {fm:<16}")

    print(f"{'='*80}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run continual learning experiments')
    parser.add_argument('--dataset', type=str, default='split_mnist',
                       choices=['split_mnist', 'split_cifar10'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456])
    parser.add_argument('--num_tasks', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--save_dir', type=str, default='results')
    parser.add_argument('--quiet', action='store_true')

    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    all_results, summary = run_all_experiments(
        dataset_name=args.dataset,
        seeds=args.seeds,
        num_tasks=args.num_tasks,
        epochs_per_task=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        save_dir=args.save_dir,
        verbose=not args.quiet
    )

    print_summary_table(summary, args.dataset)
