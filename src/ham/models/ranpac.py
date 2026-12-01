"""RanPAC classification head (McDonnell et al., NeurIPS 2023).

Random ReLU projection of the features followed by ridge regression on accumulated statistics.
Ported from the ATLAS lab toolkit (cl_toolkit/heads.py, RanPAC) with the same defaults: 10,000
random features, statistics in float64, ridge strength chosen from {1e-8, ..., 1e8} by the lowest
mean squared error on held-out samples.

Ridge selection over all tasks seen so far. RanPAC picks the ridge after each task by fitting on
80% of that task's features and scoring the other 20%. With small tasks (60-120 images, as in
CUB-200 or ImageNet-A split into 50 or 100 tasks) that choice swings between the ends of the grid,
and a tiny ridge on the accumulated Gram matrix, which then holds fewer samples than random
features, makes the final solve near-singular: some seeds ended at chance accuracy. Here every
task's samples are split 80/20 into fitting and validation statistics, both summed over all tasks
seen so far. The ridge is the one whose fit on all fitting statistics has the lowest error on all
validation statistics, and the head is then solved on all statistics with that ridge. As in
RanPAC, only sums over samples are kept, never features.

The head is training-free, so it has no recency bias towards the latest task's classes. It is
solved when first used after new statistics arrive.
"""

from typing import Optional, Sequence

import torch
import torch.nn.functional as F


class RanPACHead:
    def __init__(
        self,
        num_classes: int,
        proj_dim: int = 10000,
        lambdas: Optional[Sequence[float]] = None,
        seed: int = 0,
        stats_device: str = "cpu",
        val_fraction: float = 0.2,
    ):
        self.num_classes = num_classes
        self.proj_dim = proj_dim
        self.seed = seed
        self.stats_device = torch.device(stats_device)
        self.lambdas = list(lambdas) if lambdas is not None else [10.0 ** e for e in range(-8, 9)]
        self.val_fraction = val_fraction
        self.ridge = None         # chosen by the last solve
        self.num_updates = 0      # tasks added so far
        self._W = None            # random projection
        self._fit = self._val = None   # [G, Q] summed over fitting / validation samples
        self._n = None            # samples per class
        self._n_val = 0           # validation samples
        self._Wout = None         # solved output weights, None when stale
        self._cache = {}          # device -> (W, Wout, unseen mask) for inference

    def _h(self, feats, W):
        return F.relu(feats @ W)

    def split(self, n: int, task: int):
        """Fitting and validation indices of task `task`'s n samples (seeded by the head's seed)."""
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(1_000_003 * self.seed + task))
        cut = int((1.0 - self.val_fraction) * n)
        return perm[:cut], perm[cut:]

    @torch.no_grad()
    def update(self, feats: torch.Tensor, labels: torch.Tensor):
        """Add one task's training features and labels to the statistics."""
        feats = feats.float().to(self.stats_device)
        labels = labels.long().to(self.stats_device)
        if self._W is None:
            g = torch.Generator().manual_seed(self.seed)
            self._W = torch.randn(feats.size(1), self.proj_dim, generator=g).to(self.stats_device)
            zeros = lambda *shape: torch.zeros(*shape, dtype=torch.float64, device=self.stats_device)
            self._fit = [zeros(self.proj_dim, self.proj_dim), zeros(self.proj_dim, self.num_classes)]
            self._val = [zeros(self.proj_dim, self.proj_dim), zeros(self.proj_dim, self.num_classes)]
            self._n = torch.zeros(self.num_classes, device=self.stats_device)
        H = self._h(feats, self._W).double()
        Y = F.one_hot(labels, self.num_classes).double()
        tr, va = (i.to(self.stats_device) for i in self.split(len(H), self.num_updates))
        for (G, Q), idx in ((self._fit, tr), (self._val, va)):
            G += H[idx].T @ H[idx]
            Q += H[idx].T @ Y[idx]
        self._n_val += len(va)
        self._n.index_add_(0, labels, torch.ones_like(labels, dtype=self._n.dtype))
        self.num_updates += 1
        self._Wout, self._cache = None, {}

    @torch.no_grad()
    def ridge_mses(self):
        """Mean squared error on all validation samples (seen classes) of the ridge fit on all
        fitting samples, for each candidate ridge."""
        if self._n_val == 0:
            raise RuntimeError("RanPAC head has no validation samples.")
        seen = self._n > 0
        (G, Q), (Gv, Qv) = self._fit, self._val
        Q, Qv = Q[:, seen], Qv[:, seen]
        evals, V = torch.linalg.eigh(G)
        evals = evals.clamp_min(0.0)               # G is positive semi-definite
        P = V.T @ Q
        entries = self._n_val * int(seen.sum())
        mses = []
        for lam in self.lambdas:
            W = V @ (P / (evals + lam).unsqueeze(1))   # (G + lam I)^-1 Q
            # sum over validation samples of |H W - Y|^2 = tr(W'GvW) - 2 tr(W'Qv) + n_val
            sse = (W * (Gv @ W)).sum() - 2.0 * (W * Qv).sum() + self._n_val
            mses.append((sse / entries).item())
        return mses

    @torch.no_grad()
    def solve(self):
        """Choose the ridge, then solve the head on all statistics (fitting and validation)."""
        if self._fit is None:
            raise RuntimeError("RanPAC head has no statistics yet.")
        mses = self.ridge_mses()
        self.ridge = self.lambdas[mses.index(min(mses))]
        G = self._fit[0] + self._val[0]
        G.diagonal().add_(self.ridge)
        self._Wout = torch.linalg.solve(G, self._fit[1] + self._val[1]).float()
        self._cache = {}

    @torch.no_grad()
    def logits(self, feats: torch.Tensor) -> torch.Tensor:
        """Class scores; classes never seen in training get -inf."""
        if self._Wout is None:
            self.solve()
        device = feats.device
        if device not in self._cache:
            self._cache[device] = (self._W.to(device), self._Wout.to(device), (self._n == 0).to(device))
        W, Wout, unseen = self._cache[device]
        scores = self._h(feats.float(), W) @ Wout
        return scores.masked_fill(unseen.unsqueeze(0), float("-inf"))
