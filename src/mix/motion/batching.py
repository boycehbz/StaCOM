"""Ordered window loading and optional accumulation of per-window motion gradients."""
import torch
from torch.utils.data import DataLoader


class MotionWindows:
    def __init__(self, train):
        self.train = train

    def __getitem__(self, token):
        source, index, _ = token
        return self.train[source]['pairs'][index]


def load_windows(train, order, workers):
    dataset = MotionWindows(train)
    if workers == 0:
        return (dataset[token] for token in order)
    # Workers read CPU data only. An independent generator preserves the model's RNG.
    return DataLoader(dataset, sampler=order, batch_size=None, num_workers=workers,
                      prefetch_factor=1, generator=torch.Generator().manual_seed(42))


class WindowGradients:
    """Average the existing constrained window gradients before a motion AdamW step."""
    def __init__(self, optimizer, batch_size):
        self.optimizer = optimizer
        self.params = [p for group in optimizer.param_groups for p in group['params']]
        self.batch_size = batch_size
        self.pending = {}
        self.count = 0

    def zero_grad(self, **kwargs):
        self.optimizer.zero_grad(**kwargs)

    @torch.no_grad()
    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is not None:
                if i in self.pending:
                    self.pending[i].add_(p.grad)
                else:
                    self.pending[i] = p.grad.detach().clone()
        self.count += 1
        if self.count == self.batch_size:
            self.flush()

    @torch.no_grad()
    def flush(self):
        if not self.count:
            return
        self.optimizer.zero_grad(set_to_none=True)
        for i, total in self.pending.items():
            self.params[i].grad = total.div_(self.count)
        self.optimizer.step()
        self.pending.clear()
        self.count = 0

    def state_dict(self):
        return dict(count=self.count, pending=self.pending)

    def load_state_dict(self, state):
        self.count = state['count']
        self.pending = {i: grad.to(self.params[i]) for i, grad in state['pending'].items()}
