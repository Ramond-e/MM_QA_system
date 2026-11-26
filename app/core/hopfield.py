"""Modern Hopfield retrieval.

The update is ξ' = Mᵀ softmax(β s + log strength). For separated patterns,
s = Mξ. When text embeddings collapse, s is bigram coverage and does not
depend on the current state.
"""

import torch
import torch.nn.functional as F


class ModernHopfield:
    def __init__(self, beta=8.0, iters=6):
        self.beta = beta
        self.iters = iters

    def _energy(self, xi, patterns, beta):
        logsumexp = torch.logsumexp(beta * (patterns @ xi), 0) / beta
        return float(-logsumexp + 0.5 * (xi @ xi))

    def retrieve(self, query, patterns, beta=None, strength=None, coverage=None):
        if patterns.ndim != 2 or patterns.shape[0] == 0:
            raise RuntimeError("联想记忆为空")
        if query.shape[0] != patterns.shape[1]:
            raise RuntimeError("查询向量维数与记忆不一致")
        beta = self.beta if beta is None else float(beta)
        patterns = patterns.detach().float().cpu()
        xi = query.detach().float().cpu().clone()
        prior = None
        if strength is not None:
            prior = torch.log(strength.detach().float().cpu().reshape(-1).clamp(min=1e-6))
            if prior.shape[0] != patterns.shape[0]:
                raise RuntimeError("强度条数与记忆不一致")
        if coverage is not None:
            coverage = coverage.detach().float().cpu().reshape(-1)
            if coverage.shape[0] != patterns.shape[0]:
                raise RuntimeError("覆盖率条数与记忆不一致")
        energy, acts, activation = [], [], None
        for _ in range(self.iters):
            # Record energy before the update. Collapsed vectors reach an attractor
            # on the first step, so a post-update curve is flat.
            energy.append(self._energy(xi, patterns, beta))
            if coverage is None:
                logits = beta * (patterns @ xi)
            else:
                logits = beta * coverage
            if prior is not None:
                logits = logits + prior
            activation = F.softmax(logits, 0)
            xi = F.normalize(patterns.t() @ activation, dim=0)
            acts.append(activation)
        return {
            "xi_star": xi,
            "activation": activation,
            "energy_curve": energy,
            "steps": acts,
        }
