"""
Dataset loading and splitting for continual learning experiments.
Implements Split-MNIST and Split-CIFAR-10 benchmarks.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
import numpy as np

try:
    from datasets import load_from_disk
    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False


class SplitDataset(Dataset):
    """Wrapper for task-specific subset of a dataset."""
    def __init__(self, data, targets, transform=None):
        self.data = data
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]
        target = self.targets[idx]

        if self.transform:
            img = self.transform(img)

        return img, target


def load_mnist(data_dir='datasets/mnist'):
    """Load MNIST dataset from HuggingFace format."""
    dataset = load_from_disk(data_dir)

    # Convert to numpy arrays
    train_data = np.array([np.array(img) for img in dataset['train']['image']])
    train_labels = np.array(dataset['train']['label'])
    test_data = np.array([np.array(img) for img in dataset['test']['image']])
    test_labels = np.array(dataset['test']['label'])

    return train_data, train_labels, test_data, test_labels


def load_cifar10(data_dir='datasets/cifar10'):
    """Load CIFAR-10 dataset from HuggingFace format."""
    dataset = load_from_disk(data_dir)

    # Convert to numpy arrays
    train_data = np.array([np.array(img) for img in dataset['train']['img']])
    train_labels = np.array(dataset['train']['label'])
    test_data = np.array([np.array(img) for img in dataset['test']['img']])
    test_labels = np.array(dataset['test']['label'])

    return train_data, train_labels, test_data, test_labels


def create_split_mnist(num_tasks=5, data_dir='datasets/mnist'):
    """
    Create Split-MNIST benchmark.

    Splits MNIST into 5 tasks:
    - Task 0: digits 0-1
    - Task 1: digits 2-3
    - Task 2: digits 4-5
    - Task 3: digits 6-7
    - Task 4: digits 8-9

    Returns:
        tasks_train: List of (data, labels) tuples for training
        tasks_test: List of (data, labels) tuples for testing
        classes_per_task: List of class indices per task
    """
    train_data, train_labels, test_data, test_labels = load_mnist(data_dir)

    # MNIST transform: normalize and add channel dimension
    def transform_mnist(img):
        # img is (28, 28) uint8
        img = torch.from_numpy(img).float() / 255.0
        img = img.unsqueeze(0)  # Add channel dim: (1, 28, 28)
        img = (img - 0.1307) / 0.3081  # Normalize
        return img

    classes_per_task = [[i*2, i*2+1] for i in range(num_tasks)]
    tasks_train = []
    tasks_test = []

    for task_id, classes in enumerate(classes_per_task):
        # Filter training data
        train_mask = np.isin(train_labels, classes)
        task_train_data = train_data[train_mask]
        task_train_labels = train_labels[train_mask]
        # Remap labels to 0-9 (keep original labels for now)

        # Filter test data
        test_mask = np.isin(test_labels, classes)
        task_test_data = test_data[test_mask]
        task_test_labels = test_labels[test_mask]

        tasks_train.append(SplitDataset(task_train_data, task_train_labels, transform_mnist))
        tasks_test.append(SplitDataset(task_test_data, task_test_labels, transform_mnist))

    return tasks_train, tasks_test, classes_per_task


def create_split_cifar10(num_tasks=5, data_dir='datasets/cifar10'):
    """
    Create Split-CIFAR-10 benchmark.

    Splits CIFAR-10 into 5 tasks (2 classes each):
    - Task 0: airplane, automobile
    - Task 1: bird, cat
    - Task 2: deer, dog
    - Task 3: frog, horse
    - Task 4: ship, truck

    Returns:
        tasks_train: List of (data, labels) tuples for training
        tasks_test: List of (data, labels) tuples for testing
        classes_per_task: List of class indices per task
    """
    train_data, train_labels, test_data, test_labels = load_cifar10(data_dir)

    # CIFAR-10 transform
    def transform_cifar_train(img):
        # img is (32, 32, 3) uint8
        img = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0  # (3, 32, 32)
        # Normalize with CIFAR-10 stats
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
        std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
        img = (img - mean) / std
        return img

    def transform_cifar_test(img):
        img = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
        std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
        img = (img - mean) / std
        return img

    classes_per_task = [[i*2, i*2+1] for i in range(num_tasks)]
    tasks_train = []
    tasks_test = []

    for task_id, classes in enumerate(classes_per_task):
        # Filter training data
        train_mask = np.isin(train_labels, classes)
        task_train_data = train_data[train_mask]
        task_train_labels = train_labels[train_mask]

        # Filter test data
        test_mask = np.isin(test_labels, classes)
        task_test_data = test_data[test_mask]
        task_test_labels = test_labels[test_mask]

        tasks_train.append(SplitDataset(task_train_data, task_train_labels, transform_cifar_train))
        tasks_test.append(SplitDataset(task_test_data, task_test_labels, transform_cifar_test))

    return tasks_train, tasks_test, classes_per_task


class ReplayBuffer:
    """
    Experience replay buffer for storing and sampling past experiences.
    Uses reservoir sampling to maintain a fixed-size buffer.
    """
    def __init__(self, buffer_size=500):
        self.buffer_size = buffer_size
        self.buffer = []
        self.seen = 0

    def add(self, data, target):
        """Add a sample to the buffer using reservoir sampling."""
        if len(self.buffer) < self.buffer_size:
            self.buffer.append((data.clone(), target))
        else:
            # Reservoir sampling
            idx = np.random.randint(0, self.seen + 1)
            if idx < self.buffer_size:
                self.buffer[idx] = (data.clone(), target)
        self.seen += 1

    def add_batch(self, data, targets):
        """Add a batch of samples to the buffer."""
        for i in range(data.size(0)):
            self.add(data[i], targets[i].item())

    def sample(self, batch_size):
        """Sample a batch from the buffer."""
        if len(self.buffer) == 0:
            return None, None

        batch_size = min(batch_size, len(self.buffer))
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)

        data = torch.stack([self.buffer[i][0] for i in indices])
        targets = torch.tensor([self.buffer[i][1] for i in indices])

        return data, targets

    def __len__(self):
        return len(self.buffer)


def get_dataloaders(dataset_name, num_tasks=5, batch_size=32, num_workers=0):
    """
    Get dataloaders for continual learning experiments.

    Args:
        dataset_name: 'split_mnist' or 'split_cifar10'
        num_tasks: Number of tasks to split into
        batch_size: Batch size for training
        num_workers: Number of data loading workers

    Returns:
        train_loaders: List of DataLoaders for training (one per task)
        test_loaders: List of DataLoaders for testing (one per task)
        classes_per_task: List of class indices per task
    """
    if dataset_name.lower() == 'split_mnist':
        tasks_train, tasks_test, classes_per_task = create_split_mnist(num_tasks)
    elif dataset_name.lower() == 'split_cifar10':
        tasks_train, tasks_test, classes_per_task = create_split_cifar10(num_tasks)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    train_loaders = [
        DataLoader(task, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        for task in tasks_train
    ]
    test_loaders = [
        DataLoader(task, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        for task in tasks_test
    ]

    return train_loaders, test_loaders, classes_per_task
