"""Ebbinghaus decay. Strength is computed at query time and is not stored."""

import math
import torch


class MemoryDynamics:
    def __init__(self, lam=0.15):
        self.lam = lam

    def strength(self, t_create, now, t_rehearse=None):
        t0 = t_create if t_rehearse is None else t_rehearse
        return math.exp(-self.lam * max(0.0, now - t0))

    def strengths(self, store, now):
        if store.n == 0:
            return torch.zeros(0)
        return torch.tensor([
            self.strength(store.t_create[i], now, store.rehearse.get(i))
            for i in range(store.n)
        ], dtype=torch.float32)

    def rehearse(self, idx, store, now):
        store.mark_rehearse(idx, now)
