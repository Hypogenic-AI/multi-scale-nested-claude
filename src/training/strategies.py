"""
Continual learning strategies for experiments.
Implements: Naive, EWC, Experience Replay, CLS-ER, and MS-HMS (Multi-Scale Hierarchical Memory System).
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict


class BaseStrategy:
    """Base class for continual learning strategies."""

    def __init__(self, model, optimizer, device='cuda'):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.task_id = 0

    def before_task(self, task_id):
        """Called before training on a new task."""
        self.task_id = task_id

    def after_task(self, task_id, dataloader):
        """Called after training on a task."""
        pass

    def train_epoch(self, dataloader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for data, target in dataloader:
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = F.cross_entropy(output, target)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

        return total_loss / len(dataloader), correct / total

    @torch.no_grad()
    def evaluate(self, dataloader):
        """Evaluate on a dataloader."""
        self.model.eval()
        correct = 0
        total = 0

        for data, target in dataloader:
            data, target = data.to(self.device), target.to(self.device)
            output = self.model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

        return correct / total if total > 0 else 0


class NaiveStrategy(BaseStrategy):
    """Naive fine-tuning without any continual learning method."""
    pass


class EWCStrategy(BaseStrategy):
    """
    Elastic Weight Consolidation (Kirkpatrick et al., 2017).
    Protects important weights using Fisher information matrix.
    """

    def __init__(self, model, optimizer, device='cuda', ewc_lambda=5000):
        super().__init__(model, optimizer, device)
        self.ewc_lambda = ewc_lambda
        self.fisher = {}
        self.params_old = {}

    def after_task(self, task_id, dataloader):
        """Compute Fisher information after each task."""
        self.model.eval()

        # Initialize Fisher information
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters() if p.requires_grad}

        for data, target in dataloader:
            data, target = data.to(self.device), target.to(self.device)
            self.model.zero_grad()
            output = self.model(data)
            # Use log probability of predicted class
            loss = F.cross_entropy(output, target)
            loss.backward()

            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.data.pow(2) * data.size(0)

        # Normalize by number of samples
        num_samples = len(dataloader.dataset)
        for n in fisher:
            fisher[n] /= num_samples

        # Accumulate Fisher information
        for n in fisher:
            if n in self.fisher:
                self.fisher[n] = self.fisher[n] + fisher[n]
            else:
                self.fisher[n] = fisher[n].clone()

        # Store old parameters
        self.params_old = {n: p.data.clone() for n, p in self.model.named_parameters() if p.requires_grad}

    def train_epoch(self, dataloader):
        """Train with EWC regularization."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for data, target in dataloader:
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = F.cross_entropy(output, target)

            # Add EWC penalty
            if self.fisher:
                ewc_loss = 0
                for n, p in self.model.named_parameters():
                    if n in self.fisher:
                        ewc_loss += (self.fisher[n] * (p - self.params_old[n]).pow(2)).sum()
                loss += (self.ewc_lambda / 2) * ewc_loss

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

        return total_loss / len(dataloader), correct / total


class ReplayStrategy(BaseStrategy):
    """
    Experience Replay with a fixed-size buffer.
    Simple but effective baseline.
    """

    def __init__(self, model, optimizer, device='cuda', buffer_size=500, replay_batch_size=32):
        super().__init__(model, optimizer, device)
        self.buffer_size = buffer_size
        self.replay_batch_size = replay_batch_size
        self.buffer = []
        self.seen = 0

    def add_to_buffer(self, data, target):
        """Add samples to buffer using reservoir sampling."""
        for i in range(data.size(0)):
            if len(self.buffer) < self.buffer_size:
                self.buffer.append((data[i].cpu().clone(), target[i].cpu().clone()))
            else:
                idx = torch.randint(0, self.seen + 1, (1,)).item()
                if idx < self.buffer_size:
                    self.buffer[idx] = (data[i].cpu().clone(), target[i].cpu().clone())
            self.seen += 1

    def sample_from_buffer(self):
        """Sample a batch from the buffer."""
        if len(self.buffer) == 0:
            return None, None

        batch_size = min(self.replay_batch_size, len(self.buffer))
        indices = torch.randperm(len(self.buffer))[:batch_size]

        data = torch.stack([self.buffer[i][0] for i in indices])
        targets = torch.stack([self.buffer[i][1] for i in indices])

        return data, targets

    def train_epoch(self, dataloader):
        """Train with experience replay."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for data, target in dataloader:
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = F.cross_entropy(output, target)

            # Add replay samples
            replay_data, replay_target = self.sample_from_buffer()
            if replay_data is not None:
                replay_data = replay_data.to(self.device)
                replay_target = replay_target.to(self.device)
                replay_output = self.model(replay_data)
                loss += F.cross_entropy(replay_output, replay_target)

            loss.backward()
            self.optimizer.step()

            # Add to buffer
            self.add_to_buffer(data.detach(), target.detach())

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

        return total_loss / len(dataloader), correct / total


class CLSERStrategy(BaseStrategy):
    """
    CLS-ER: Complementary Learning Systems with Experience Replay (Arani et al., 2022).
    Uses dual semantic memory: plastic (fast) and stable (slow) models.
    """

    def __init__(self, model, optimizer, device='cuda', buffer_size=500, replay_batch_size=32,
                 stable_ema=0.999, plastic_ema=0.99, alpha=0.5):
        super().__init__(model, optimizer, device)
        self.buffer_size = buffer_size
        self.replay_batch_size = replay_batch_size
        self.stable_ema = stable_ema
        self.plastic_ema = plastic_ema
        self.alpha = alpha  # Distillation weight

        # Create stable and plastic models
        self.plastic_model = copy.deepcopy(model).to(device)
        self.stable_model = copy.deepcopy(model).to(device)

        # Buffer
        self.buffer = []
        self.seen = 0

    def add_to_buffer(self, data, target):
        """Add samples to buffer using reservoir sampling."""
        for i in range(data.size(0)):
            if len(self.buffer) < self.buffer_size:
                self.buffer.append((data[i].cpu().clone(), target[i].cpu().clone()))
            else:
                idx = torch.randint(0, self.seen + 1, (1,)).item()
                if idx < self.buffer_size:
                    self.buffer[idx] = (data[i].cpu().clone(), target[i].cpu().clone())
            self.seen += 1

    def sample_from_buffer(self):
        """Sample a batch from the buffer."""
        if len(self.buffer) == 0:
            return None, None

        batch_size = min(self.replay_batch_size, len(self.buffer))
        indices = torch.randperm(len(self.buffer))[:batch_size]

        data = torch.stack([self.buffer[i][0] for i in indices])
        targets = torch.stack([self.buffer[i][1] for i in indices])

        return data, targets

    def update_ema_models(self):
        """Update EMA models (plastic and stable)."""
        # Update plastic model (faster updates)
        for param, plastic_param in zip(self.model.parameters(), self.plastic_model.parameters()):
            plastic_param.data = self.plastic_ema * plastic_param.data + (1 - self.plastic_ema) * param.data

        # Update stable model (slower updates)
        for param, stable_param in zip(self.model.parameters(), self.stable_model.parameters()):
            stable_param.data = self.stable_ema * stable_param.data + (1 - self.stable_ema) * param.data

    def train_epoch(self, dataloader):
        """Train with CLS-ER strategy."""
        self.model.train()
        self.plastic_model.eval()
        self.stable_model.eval()
        total_loss = 0
        correct = 0
        total = 0

        for data, target in dataloader:
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = F.cross_entropy(output, target)

            # Distillation from stable model
            with torch.no_grad():
                stable_output = self.stable_model(data)
            kl_loss = F.kl_div(
                F.log_softmax(output, dim=1),
                F.softmax(stable_output, dim=1),
                reduction='batchmean'
            )
            loss += self.alpha * kl_loss

            # Add replay samples with consistency regularization
            replay_data, replay_target = self.sample_from_buffer()
            if replay_data is not None:
                replay_data = replay_data.to(self.device)
                replay_target = replay_target.to(self.device)
                replay_output = self.model(replay_data)

                # CE loss on replay
                loss += F.cross_entropy(replay_output, replay_target)

                # Consistency with plastic model
                with torch.no_grad():
                    plastic_replay_output = self.plastic_model(replay_data)
                kl_replay = F.kl_div(
                    F.log_softmax(replay_output, dim=1),
                    F.softmax(plastic_replay_output, dim=1),
                    reduction='batchmean'
                )
                loss += self.alpha * kl_replay

            loss.backward()
            self.optimizer.step()

            # Update EMA models
            self.update_ema_models()

            # Add to buffer
            self.add_to_buffer(data.detach(), target.detach())

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

        return total_loss / len(dataloader), correct / total

    @torch.no_grad()
    def evaluate(self, dataloader):
        """Evaluate using the stable model (best for retention)."""
        self.stable_model.eval()
        correct = 0
        total = 0

        for data, target in dataloader:
            data, target = data.to(self.device), target.to(self.device)
            # Use ensemble of models for prediction
            output = self.model(data) + self.stable_model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

        return correct / total if total > 0 else 0


class MSHMSStrategy(BaseStrategy):
    """
    Multi-Scale Hierarchical Memory System (MS-HMS).
    Extends CLS-ER with a third "medium-term" memory level.

    Architecture:
    - Fast Memory: Updates every batch, captures new patterns rapidly
    - Medium Memory: Updates every N batches via EMA from fast, moderate retention
    - Slow Memory: Updates every M batches via EMA from medium, long retention

    Knowledge flows: Fast -> Medium -> Slow
    """

    def __init__(self, model, optimizer, device='cuda', buffer_size=500, replay_batch_size=32,
                 fast_ema=0.99, medium_ema=0.995, slow_ema=0.999,
                 medium_update_freq=5, slow_update_freq=20,
                 alpha_medium=0.3, alpha_slow=0.3):
        super().__init__(model, optimizer, device)
        self.buffer_size = buffer_size
        self.replay_batch_size = replay_batch_size

        # EMA decay rates
        self.fast_ema = fast_ema
        self.medium_ema = medium_ema
        self.slow_ema = slow_ema

        # Update frequencies
        self.medium_update_freq = medium_update_freq
        self.slow_update_freq = slow_update_freq

        # Distillation weights
        self.alpha_medium = alpha_medium
        self.alpha_slow = alpha_slow

        # Create three-level memory hierarchy
        self.fast_model = copy.deepcopy(model).to(device)    # Most plastic
        self.medium_model = copy.deepcopy(model).to(device)  # Moderate
        self.slow_model = copy.deepcopy(model).to(device)    # Most stable

        # Buffer
        self.buffer = []
        self.seen = 0

        # Batch counter for update scheduling
        self.batch_count = 0

    def add_to_buffer(self, data, target):
        """Add samples to buffer using reservoir sampling."""
        for i in range(data.size(0)):
            if len(self.buffer) < self.buffer_size:
                self.buffer.append((data[i].cpu().clone(), target[i].cpu().clone()))
            else:
                idx = torch.randint(0, self.seen + 1, (1,)).item()
                if idx < self.buffer_size:
                    self.buffer[idx] = (data[i].cpu().clone(), target[i].cpu().clone())
            self.seen += 1

    def sample_from_buffer(self):
        """Sample a batch from the buffer."""
        if len(self.buffer) == 0:
            return None, None

        batch_size = min(self.replay_batch_size, len(self.buffer))
        indices = torch.randperm(len(self.buffer))[:batch_size]

        data = torch.stack([self.buffer[i][0] for i in indices])
        targets = torch.stack([self.buffer[i][1] for i in indices])

        return data, targets

    def update_memory_hierarchy(self):
        """Update the three-level memory hierarchy."""
        self.batch_count += 1

        # Always update fast model from main model
        for param, fast_param in zip(self.model.parameters(), self.fast_model.parameters()):
            fast_param.data = self.fast_ema * fast_param.data + (1 - self.fast_ema) * param.data

        # Update medium model from fast model every N batches
        if self.batch_count % self.medium_update_freq == 0:
            for fast_param, medium_param in zip(self.fast_model.parameters(), self.medium_model.parameters()):
                medium_param.data = self.medium_ema * medium_param.data + (1 - self.medium_ema) * fast_param.data

        # Update slow model from medium model every M batches
        if self.batch_count % self.slow_update_freq == 0:
            for medium_param, slow_param in zip(self.medium_model.parameters(), self.slow_model.parameters()):
                slow_param.data = self.slow_ema * slow_param.data + (1 - self.slow_ema) * medium_param.data

    def train_epoch(self, dataloader):
        """Train with MS-HMS strategy."""
        self.model.train()
        self.fast_model.eval()
        self.medium_model.eval()
        self.slow_model.eval()
        total_loss = 0
        correct = 0
        total = 0

        for data, target in dataloader:
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = F.cross_entropy(output, target)

            # Distillation from medium memory (intermediate stability)
            with torch.no_grad():
                medium_output = self.medium_model(data)
            kl_medium = F.kl_div(
                F.log_softmax(output, dim=1),
                F.softmax(medium_output, dim=1),
                reduction='batchmean'
            )
            loss += self.alpha_medium * kl_medium

            # Distillation from slow memory (long-term stability)
            with torch.no_grad():
                slow_output = self.slow_model(data)
            kl_slow = F.kl_div(
                F.log_softmax(output, dim=1),
                F.softmax(slow_output, dim=1),
                reduction='batchmean'
            )
            loss += self.alpha_slow * kl_slow

            # Add replay samples with multi-scale consistency
            replay_data, replay_target = self.sample_from_buffer()
            if replay_data is not None:
                replay_data = replay_data.to(self.device)
                replay_target = replay_target.to(self.device)
                replay_output = self.model(replay_data)

                # CE loss on replay
                loss += F.cross_entropy(replay_output, replay_target)

                # Consistency with fast model (recent knowledge)
                with torch.no_grad():
                    fast_replay = self.fast_model(replay_data)
                kl_fast_replay = F.kl_div(
                    F.log_softmax(replay_output, dim=1),
                    F.softmax(fast_replay, dim=1),
                    reduction='batchmean'
                )
                loss += 0.2 * kl_fast_replay

                # Consistency with slow model (old knowledge)
                with torch.no_grad():
                    slow_replay = self.slow_model(replay_data)
                kl_slow_replay = F.kl_div(
                    F.log_softmax(replay_output, dim=1),
                    F.softmax(slow_replay, dim=1),
                    reduction='batchmean'
                )
                loss += self.alpha_slow * kl_slow_replay

            loss.backward()
            self.optimizer.step()

            # Update memory hierarchy
            self.update_memory_hierarchy()

            # Add to buffer
            self.add_to_buffer(data.detach(), target.detach())

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

        return total_loss / len(dataloader), correct / total

    @torch.no_grad()
    def evaluate(self, dataloader):
        """Evaluate using ensemble of all memory levels."""
        self.model.eval()
        self.fast_model.eval()
        self.medium_model.eval()
        self.slow_model.eval()
        correct = 0
        total = 0

        for data, target in dataloader:
            data, target = data.to(self.device), target.to(self.device)
            # Ensemble prediction (weighted toward stable models for retention)
            output = (0.2 * self.model(data) +
                     0.2 * self.fast_model(data) +
                     0.3 * self.medium_model(data) +
                     0.3 * self.slow_model(data))
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

        return correct / total if total > 0 else 0


def get_strategy(name, model, optimizer, device='cuda', **kwargs):
    """Factory function to get a continual learning strategy."""
    strategies = {
        'naive': NaiveStrategy,
        'ewc': EWCStrategy,
        'replay': ReplayStrategy,
        'cls_er': CLSERStrategy,
        'ms_hms': MSHMSStrategy,
    }

    if name.lower() not in strategies:
        raise ValueError(f"Unknown strategy: {name}. Available: {list(strategies.keys())}")

    return strategies[name.lower()](model, optimizer, device, **kwargs)
