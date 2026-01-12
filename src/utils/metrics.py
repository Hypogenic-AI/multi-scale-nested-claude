"""
Evaluation metrics for continual learning experiments.
Implements: Average Accuracy, Backward Transfer, Forward Transfer, Forgetting Measure.
"""

import numpy as np
from typing import List, Dict


def compute_average_accuracy(accuracy_matrix: np.ndarray) -> float:
    """
    Compute Average Accuracy (ACC) after training on all tasks.

    ACC = (1/T) * sum_t A_{T,t}

    Args:
        accuracy_matrix: T x T matrix where A[i,j] is accuracy on task j after training on task i

    Returns:
        Average accuracy on all tasks after final training
    """
    T = accuracy_matrix.shape[0]
    return np.mean(accuracy_matrix[-1, :])


def compute_backward_transfer(accuracy_matrix: np.ndarray) -> float:
    """
    Compute Backward Transfer (BWT).
    Measures how much learning new tasks affects performance on old tasks.

    BWT = (1/(T-1)) * sum_t (A_{T,t} - A_{t,t})

    Negative BWT indicates forgetting.

    Args:
        accuracy_matrix: T x T matrix where A[i,j] is accuracy on task j after training on task i

    Returns:
        Average backward transfer (negative = forgetting)
    """
    T = accuracy_matrix.shape[0]
    if T < 2:
        return 0.0

    bwt_sum = 0
    for t in range(T - 1):
        bwt_sum += accuracy_matrix[-1, t] - accuracy_matrix[t, t]

    return bwt_sum / (T - 1)


def compute_forward_transfer(accuracy_matrix: np.ndarray, random_init_acc: np.ndarray = None) -> float:
    """
    Compute Forward Transfer (FWT).
    Measures how learning old tasks helps with new tasks (zero-shot).

    FWT = (1/(T-1)) * sum_{t>0} (A_{t-1,t} - baseline_t)

    Args:
        accuracy_matrix: T x T matrix where A[i,j] is accuracy on task j after training on task i
        random_init_acc: Baseline accuracy with random initialization (default: 0.1 for 10-class)

    Returns:
        Average forward transfer
    """
    T = accuracy_matrix.shape[0]
    if T < 2:
        return 0.0

    if random_init_acc is None:
        random_init_acc = np.full(T, 0.1)  # 10% for random guess with 10 classes

    fwt_sum = 0
    for t in range(1, T):
        fwt_sum += accuracy_matrix[t-1, t] - random_init_acc[t]

    return fwt_sum / (T - 1)


def compute_forgetting_measure(accuracy_matrix: np.ndarray) -> float:
    """
    Compute Forgetting Measure (FM).
    Measures the maximum performance drop on each task.

    FM = (1/(T-1)) * sum_t (max_k A_{k,t} - A_{T,t})

    Args:
        accuracy_matrix: T x T matrix where A[i,j] is accuracy on task j after training on task i

    Returns:
        Average forgetting (always non-negative)
    """
    T = accuracy_matrix.shape[0]
    if T < 2:
        return 0.0

    fm_sum = 0
    for t in range(T - 1):
        max_acc = np.max(accuracy_matrix[:, t])
        fm_sum += max_acc - accuracy_matrix[-1, t]

    return fm_sum / (T - 1)


def compute_all_metrics(accuracy_matrix: np.ndarray) -> Dict[str, float]:
    """
    Compute all continual learning metrics.

    Args:
        accuracy_matrix: T x T matrix where A[i,j] is accuracy on task j after training on task i

    Returns:
        Dictionary with all metrics
    """
    return {
        'average_accuracy': compute_average_accuracy(accuracy_matrix),
        'backward_transfer': compute_backward_transfer(accuracy_matrix),
        'forward_transfer': compute_forward_transfer(accuracy_matrix),
        'forgetting_measure': compute_forgetting_measure(accuracy_matrix),
    }


def print_metrics(metrics: Dict[str, float], method_name: str = ""):
    """Pretty print metrics."""
    print(f"\n{'='*50}")
    if method_name:
        print(f"Metrics for {method_name}")
    print(f"{'='*50}")
    print(f"Average Accuracy (ACC):     {metrics['average_accuracy']*100:.2f}%")
    print(f"Backward Transfer (BWT):    {metrics['backward_transfer']*100:.2f}%")
    print(f"Forward Transfer (FWT):     {metrics['forward_transfer']*100:.2f}%")
    print(f"Forgetting Measure (FM):    {metrics['forgetting_measure']*100:.2f}%")
    print(f"{'='*50}\n")


def format_accuracy_matrix(accuracy_matrix: np.ndarray) -> str:
    """Format accuracy matrix as a string table."""
    T = accuracy_matrix.shape[0]
    header = "Task " + " ".join([f"T{i}" for i in range(T)])

    rows = []
    for i in range(T):
        row = f"After T{i}: " + " ".join([f"{accuracy_matrix[i,j]*100:5.1f}" for j in range(T)])
        rows.append(row)

    return header + "\n" + "\n".join(rows)
