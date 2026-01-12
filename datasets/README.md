# Downloaded Datasets

This directory contains datasets for the Multi-Scale Nested Learning research project on continual learning. Data files are NOT committed to git due to size. Follow the download instructions below.

## Quick Start

To download all datasets, run:
```bash
python datasets/download.py
```

Or use the HuggingFace datasets library as described below.

---

## Dataset 1: MNIST

### Overview
- **Source**: HuggingFace `ylecun/mnist`
- **Size**: 70,000 images (60,000 train, 10,000 test)
- **Format**: HuggingFace Dataset
- **Task**: Digit classification (10 classes: 0-9)
- **Image Size**: 28x28 grayscale
- **License**: CC BY-SA 3.0

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
mnist = load_dataset("ylecun/mnist")
mnist.save_to_disk("datasets/mnist")
```

### Loading the Dataset
```python
from datasets import load_from_disk
mnist = load_from_disk("datasets/mnist")
print(f"Train: {len(mnist['train'])}, Test: {len(mnist['test'])}")
```

### Continual Learning Splits

**Split-MNIST Protocol** (5 tasks, 2 classes each):
```python
def create_split_mnist(dataset):
    """Create 5 binary classification tasks from MNIST."""
    tasks = []
    for task_id in range(5):
        class_a, class_b = task_id * 2, task_id * 2 + 1
        task_data = dataset.filter(lambda x: x['label'] in [class_a, class_b])
        tasks.append(task_data)
    return tasks

# Task 0: digits 0, 1
# Task 1: digits 2, 3
# Task 2: digits 4, 5
# Task 3: digits 6, 7
# Task 4: digits 8, 9
```

**Permuted-MNIST Protocol**:
```python
import numpy as np

def create_permuted_mnist(dataset, n_tasks=10, seed=42):
    """Create n_tasks versions of MNIST with random pixel permutations."""
    rng = np.random.RandomState(seed)
    permutations = [rng.permutation(28*28) for _ in range(n_tasks)]

    def apply_permutation(example, perm):
        img = np.array(example['image']).flatten()
        return {'image': img[perm].reshape(28, 28), 'label': example['label']}

    return permutations  # Apply to images during training
```

---

## Dataset 2: CIFAR-10

### Overview
- **Source**: HuggingFace `uoft-cs/cifar10`
- **Size**: 60,000 images (50,000 train, 10,000 test)
- **Format**: HuggingFace Dataset
- **Task**: Object classification (10 classes)
- **Image Size**: 32x32 RGB
- **Classes**: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- **License**: MIT

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
cifar10 = load_dataset("uoft-cs/cifar10")
cifar10.save_to_disk("datasets/cifar10")
```

### Loading the Dataset
```python
from datasets import load_from_disk
cifar10 = load_from_disk("datasets/cifar10")
print(f"Train: {len(cifar10['train'])}, Test: {len(cifar10['test'])}")
```

### Continual Learning Splits

**Split-CIFAR-10 Protocol** (5 tasks, 2 classes each):
```python
def create_split_cifar10(dataset):
    """Create 5 binary classification tasks from CIFAR-10."""
    tasks = []
    for task_id in range(5):
        class_a, class_b = task_id * 2, task_id * 2 + 1
        task_data = dataset.filter(lambda x: x['label'] in [class_a, class_b])
        tasks.append(task_data)
    return tasks

# Task 0: airplane, automobile
# Task 1: bird, cat
# Task 2: deer, dog
# Task 3: frog, horse
# Task 4: ship, truck
```

---

## Dataset 3: CIFAR-100

### Overview
- **Source**: HuggingFace `uoft-cs/cifar100`
- **Size**: 60,000 images (50,000 train, 10,000 test)
- **Format**: HuggingFace Dataset
- **Task**: Fine-grained classification (100 classes, 20 superclasses)
- **Image Size**: 32x32 RGB
- **License**: MIT

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
cifar100 = load_dataset("uoft-cs/cifar100")
cifar100.save_to_disk("datasets/cifar100")
```

### Loading the Dataset
```python
from datasets import load_from_disk
cifar100 = load_from_disk("datasets/cifar100")
print(f"Train: {len(cifar100['train'])}, Test: {len(cifar100['test'])}")
```

### Continual Learning Splits

**Split-CIFAR-100 Protocol** (10 or 20 tasks):
```python
def create_split_cifar100(dataset, n_tasks=10):
    """Create n_tasks from CIFAR-100 (100/n_tasks classes per task)."""
    classes_per_task = 100 // n_tasks
    tasks = []
    for task_id in range(n_tasks):
        start_class = task_id * classes_per_task
        end_class = start_class + classes_per_task
        task_classes = list(range(start_class, end_class))
        task_data = dataset.filter(lambda x: x['fine_label'] in task_classes)
        tasks.append(task_data)
    return tasks
```

---

## Evaluation Metrics

### Standard Continual Learning Metrics

1. **Average Accuracy (ACC)**: Mean accuracy across all tasks after training on all tasks
   ```python
   ACC = (1/T) * sum(A_T,t for t in 1..T)
   # where A_T,t is accuracy on task t after training on all T tasks
   ```

2. **Backward Transfer (BWT)**: Measures forgetting
   ```python
   BWT = (1/(T-1)) * sum(A_T,t - A_t,t for t in 1..T-1)
   # Negative BWT indicates forgetting
   ```

3. **Forward Transfer (FWT)**: Measures zero-shot transfer
   ```python
   FWT = (1/(T-1)) * sum(A_t-1,t - random_baseline for t in 2..T)
   ```

4. **Forgetting Measure (FM)**:
   ```python
   FM = (1/(T-1)) * sum(max_k(A_k,t) - A_T,t for t in 1..T-1)
   ```

---

## Sample Data

Small sample files are saved in `datasets/samples/` for documentation purposes:
- `mnist_samples.json` - 10 MNIST samples (one per digit)
- `cifar10_samples.json` - 10 CIFAR-10 samples (one per class)

---

## Notes

### Recommended Benchmarks by Difficulty

1. **Easy**: Permuted-MNIST (10 tasks)
   - High inter-task similarity, low forgetting

2. **Medium**: Split-MNIST (5 tasks)
   - Standard CL benchmark, moderate forgetting

3. **Hard**: Split-CIFAR-10 (5 tasks)
   - More complex images, significant forgetting

4. **Very Hard**: Split-CIFAR-100 (10-20 tasks)
   - Many classes, fine-grained distinctions, severe forgetting

### Data Preprocessing

Standard preprocessing for continual learning experiments:
```python
import torchvision.transforms as transforms

# MNIST
mnist_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# CIFAR-10/100
cifar_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])
```

### Memory Buffer Sizes (for Replay Methods)

Common buffer sizes used in literature:
- MNIST: 200-1000 samples
- CIFAR-10: 200-2000 samples
- CIFAR-100: 2000-5000 samples
