"""
Visualization script for continual learning experiment results.
Creates plots for Average Accuracy, Backward Transfer, and Forgetting Measure.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def load_results(results_file):
    """Load results from JSON file."""
    with open(results_file, 'r') as f:
        return json.load(f)


def plot_summary_bar(summary, dataset_name, save_dir='figures'):
    """Create bar plots comparing methods."""
    os.makedirs(save_dir, exist_ok=True)

    methods = list(summary.keys())
    # Sort by average accuracy
    methods = sorted(methods, key=lambda x: summary[x]['average_accuracy']['mean'], reverse=True)

    # Prepare data
    acc_means = [summary[m]['average_accuracy']['mean'] * 100 for m in methods]
    acc_stds = [summary[m]['average_accuracy']['std'] * 100 for m in methods]
    bwt_means = [summary[m]['backward_transfer']['mean'] * 100 for m in methods]
    bwt_stds = [summary[m]['backward_transfer']['std'] * 100 for m in methods]
    fm_means = [summary[m]['forgetting_measure']['mean'] * 100 for m in methods]
    fm_stds = [summary[m]['forgetting_measure']['std'] * 100 for m in methods]

    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    # Method name formatting
    method_labels = [m.upper().replace('_', '-') for m in methods]
    colors = sns.color_palette("husl", len(methods))

    # Plot 1: Average Accuracy
    ax = axes[0]
    bars = ax.bar(method_labels, acc_means, yerr=acc_stds, capsize=5, color=colors)
    ax.set_ylabel('Average Accuracy (%)', fontsize=12)
    ax.set_title('Average Accuracy (Higher is Better)', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.axhline(y=20, color='gray', linestyle='--', alpha=0.5, label='Random')
    for i, (mean, std) in enumerate(zip(acc_means, acc_stds)):
        ax.text(i, mean + std + 2, f'{mean:.1f}', ha='center', fontsize=9)
    ax.tick_params(axis='x', rotation=45)

    # Plot 2: Backward Transfer
    ax = axes[1]
    bars = ax.bar(method_labels, bwt_means, yerr=bwt_stds, capsize=5, color=colors)
    ax.set_ylabel('Backward Transfer (%)', fontsize=12)
    ax.set_title('Backward Transfer (Higher is Better)', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    for i, (mean, std) in enumerate(zip(bwt_means, bwt_stds)):
        offset = -5 if mean < 0 else 5
        ax.text(i, mean + offset, f'{mean:.1f}', ha='center', fontsize=9)
    ax.tick_params(axis='x', rotation=45)

    # Plot 3: Forgetting Measure
    ax = axes[2]
    bars = ax.bar(method_labels, fm_means, yerr=fm_stds, capsize=5, color=colors)
    ax.set_ylabel('Forgetting Measure (%)', fontsize=12)
    ax.set_title('Forgetting Measure (Lower is Better)', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 100)
    for i, (mean, std) in enumerate(zip(fm_means, fm_stds)):
        ax.text(i, mean + std + 2, f'{mean:.1f}', ha='center', fontsize=9)
    ax.tick_params(axis='x', rotation=45)

    plt.suptitle(f'Continual Learning Results: {dataset_name.replace("_", " ").title()}',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    save_path = os.path.join(save_dir, f'{dataset_name}_summary.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_accuracy_matrix(all_results, dataset_name, save_dir='figures'):
    """Plot accuracy matrices for each method."""
    os.makedirs(save_dir, exist_ok=True)

    # Use first seed for visualization
    methods = list(all_results.keys())
    n_methods = len(methods)

    fig, axes = plt.subplots(1, n_methods, figsize=(4 * n_methods, 4))
    if n_methods == 1:
        axes = [axes]

    for ax, method in zip(axes, methods):
        # Get first seed's accuracy matrix
        acc_matrix = np.array(all_results[method][0]['accuracy_matrix']) * 100

        # Create heatmap
        im = ax.imshow(acc_matrix, cmap='RdYlGn', vmin=0, vmax=100)

        # Add text annotations
        for i in range(acc_matrix.shape[0]):
            for j in range(acc_matrix.shape[1]):
                if j <= i:  # Only show values for trained tasks
                    text = ax.text(j, i, f'{acc_matrix[i, j]:.0f}',
                                  ha='center', va='center', fontsize=8,
                                  color='black' if acc_matrix[i, j] > 50 else 'white')

        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels([f'T{i}' for i in range(5)])
        ax.set_yticklabels([f'After T{i}' for i in range(5)])
        ax.set_title(method.upper().replace('_', '-'), fontweight='bold')
        ax.set_xlabel('Evaluated Task')
        if ax == axes[0]:
            ax.set_ylabel('Training Stage')

    # Add colorbar
    fig.colorbar(im, ax=axes, label='Accuracy (%)', shrink=0.8)

    plt.suptitle(f'Accuracy Matrices: {dataset_name.replace("_", " ").title()}',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    save_path = os.path.join(save_dir, f'{dataset_name}_accuracy_matrices.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_task_evolution(all_results, dataset_name, save_dir='figures'):
    """Plot how each task's accuracy evolves as more tasks are learned."""
    os.makedirs(save_dir, exist_ok=True)

    methods = ['replay', 'cls_er', 'ms_hms']
    available_methods = [m for m in methods if m in all_results]

    if not available_methods:
        available_methods = list(all_results.keys())[:3]

    fig, axes = plt.subplots(1, len(available_methods), figsize=(5 * len(available_methods), 4))
    if len(available_methods) == 1:
        axes = [axes]

    colors = plt.cm.viridis(np.linspace(0, 1, 5))

    for ax, method in zip(axes, available_methods):
        # Average over seeds
        acc_matrices = [np.array(r['accuracy_matrix']) for r in all_results[method]]
        avg_matrix = np.mean(acc_matrices, axis=0) * 100

        for task_id in range(5):
            # Get accuracy for this task as training progresses
            accuracies = []
            train_stages = []
            for stage in range(task_id, 5):
                accuracies.append(avg_matrix[stage, task_id])
                train_stages.append(stage)

            ax.plot(train_stages, accuracies, marker='o', label=f'Task {task_id}',
                   color=colors[task_id], linewidth=2, markersize=6)

        ax.set_xlabel('Training Stage (After Task X)', fontsize=11)
        ax.set_ylabel('Accuracy (%)', fontsize=11)
        ax.set_title(method.upper().replace('_', '-'), fontweight='bold')
        ax.set_xticks(range(5))
        ax.set_xticklabels([f'T{i}' for i in range(5)])
        ax.set_ylim(0, 105)
        ax.legend(loc='lower left', fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'Task Accuracy Evolution: {dataset_name.replace("_", " ").title()}',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    save_path = os.path.join(save_dir, f'{dataset_name}_task_evolution.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def create_comparison_table(mnist_summary, cifar_summary):
    """Create a markdown table comparing results across datasets."""
    methods = ['naive', 'ewc', 'replay', 'cls_er', 'ms_hms']

    table = "| Method | Split-MNIST ACC | Split-MNIST BWT | Split-CIFAR-10 ACC | Split-CIFAR-10 BWT |\n"
    table += "|--------|-----------------|-----------------|--------------------|--------------------|\\n"

    for m in methods:
        mnist_acc = mnist_summary[m]['average_accuracy']
        mnist_bwt = mnist_summary[m]['backward_transfer']
        cifar_acc = cifar_summary[m]['average_accuracy']
        cifar_bwt = cifar_summary[m]['backward_transfer']

        table += f"| {m.upper().replace('_', '-')} | {mnist_acc['mean']*100:.1f} +/- {mnist_acc['std']*100:.1f} | {mnist_bwt['mean']*100:.1f} +/- {mnist_bwt['std']*100:.1f} | {cifar_acc['mean']*100:.1f} +/- {cifar_acc['std']*100:.1f} | {cifar_bwt['mean']*100:.1f} +/- {cifar_bwt['std']*100:.1f} |\\n"

    return table


def main():
    """Generate all visualizations."""
    results_dir = 'results'
    figures_dir = 'figures'

    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("husl")

    # Load MNIST results
    mnist_files = [f for f in os.listdir(results_dir) if 'mnist' in f and f.endswith('.json')]
    if mnist_files:
        mnist_results = load_results(os.path.join(results_dir, mnist_files[0]))
        print(f"Loaded: {mnist_files[0]}")

        plot_summary_bar(mnist_results['summary'], 'split_mnist', figures_dir)
        plot_accuracy_matrix(mnist_results['all_results'], 'split_mnist', figures_dir)
        plot_task_evolution(mnist_results['all_results'], 'split_mnist', figures_dir)

    # Load CIFAR-10 results
    cifar_files = [f for f in os.listdir(results_dir) if 'cifar10' in f and f.endswith('.json')]
    if cifar_files:
        cifar_results = load_results(os.path.join(results_dir, cifar_files[0]))
        print(f"Loaded: {cifar_files[0]}")

        plot_summary_bar(cifar_results['summary'], 'split_cifar10', figures_dir)
        plot_accuracy_matrix(cifar_results['all_results'], 'split_cifar10', figures_dir)
        plot_task_evolution(cifar_results['all_results'], 'split_cifar10', figures_dir)

    # Create comparison table
    if mnist_files and cifar_files:
        table = create_comparison_table(mnist_results['summary'], cifar_results['summary'])
        print("\nComparison Table:")
        print(table)

    print(f"\nAll visualizations saved to: {figures_dir}/")


if __name__ == '__main__':
    main()
