#!/usr/bin/env python3
"""
Download all datasets for the Multi-Scale Nested Learning continual learning project.

Usage:
    python datasets/download.py
"""

import os
from datasets import load_dataset


def download_mnist():
    """Download MNIST dataset from HuggingFace."""
    print("Downloading MNIST...")
    mnist = load_dataset("ylecun/mnist")
    mnist.save_to_disk("datasets/mnist")
    print(f"  Train: {len(mnist['train'])}, Test: {len(mnist['test'])}")
    return mnist


def download_cifar10():
    """Download CIFAR-10 dataset from HuggingFace."""
    print("Downloading CIFAR-10...")
    cifar10 = load_dataset("uoft-cs/cifar10")
    cifar10.save_to_disk("datasets/cifar10")
    print(f"  Train: {len(cifar10['train'])}, Test: {len(cifar10['test'])}")
    return cifar10


def download_cifar100():
    """Download CIFAR-100 dataset from HuggingFace."""
    print("Downloading CIFAR-100...")
    cifar100 = load_dataset("uoft-cs/cifar100")
    cifar100.save_to_disk("datasets/cifar100")
    print(f"  Train: {len(cifar100['train'])}, Test: {len(cifar100['test'])}")
    return cifar100


def main():
    """Download all datasets."""
    os.makedirs("datasets", exist_ok=True)

    print("=" * 60)
    print("Downloading datasets for Multi-Scale Nested Learning project")
    print("=" * 60)

    download_mnist()
    download_cifar10()
    download_cifar100()

    print("=" * 60)
    print("All datasets downloaded successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
