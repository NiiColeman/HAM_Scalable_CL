"""HAM's logic on plain tensors, independent of any training framework.

An adapter is a dict {layer name: (A, B)} with the LoRA scaling folded into B, so the update of
each layer is delta W = B @ A, with A of shape (r, d_in) and B of shape (d_out, r).

  1. Adapter operations: pruning (Eq. 5), concatenation (Eq. 6), similarity (Eq. 3).
  2. TaskGroups: the grouping during training (Sec. 3.2). Every task keeps its own pruned adapter
     and factor alpha_t; groups are reversible assignments:
       * at most G_max groups of at most `max_group_size` tasks (default ceil(T / G_max)), which
         keeps group ranks equal so the final merge needs no zero-padding;
       * a new task joins the closest group that passes tau_sim, or opens a new group while fewer
         than G_max exist;
       * if the closest group is full but the new task is closer to it than its least similar
         member, the two swap and the displaced task is placed again, never back into the group it
         just left (rule described by Eric Nuertey Coleman, RECOVERY.md item 6);
       * a group's factor is the running mean of its members' factors (Eq. 4).
     grouping="main_text" gives Sec. 3.2.2 as written instead: no capacity and no moves.
  3. Final merge of the groups (Sec. 3.3). Same-rank merges (linear, TIES, DARE-TIES, ...)
     reproduce PEFT's add_weighted_adapter, as the original code used: groups are zero-padded to
     the largest rank and the A and B stacks are merged separately with weights sqrt(w_i).
     "exact" is Eq. 7 literally (concatenation); "magmax" keeps the largest-magnitude entry per
     weight, then compresses with a truncated SVD. The weights are the learned group factors
     normalised to sum to 1, or equal weights after pre-scaling by the factors ("paper_text").
  4. HAMCore = TaskGroups + merge settings, savable between processes.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import merge_utils

Tensors = Dict[str, Tuple[torch.Tensor, torch.Tensor]]

EPS = 1e-12
GROUPING_RULES = ("balanced", "main_text")
SAME_RANK_MERGES = ("linear", "ties", "dare_ties", "dare_linear", "magnitude_prune")
SVD_MERGES = ("svd", "ties_svd", "dare_ties_svd", "dare_linear_svd", "magnitude_prune_svd")
CUSTOM_MERGES = ("exact", "magmax")
ALL_MERGES = SAME_RANK_MERGES + SVD_MERGES + CUSTOM_MERGES   # SVD merges need PEFT (vision code)
TENSOR_MERGES = SAME_RANK_MERGES + CUSTOM_MERGES             # available here without PEFT
WEIGHTINGS = ("normalized_alpha", "paper_text", "equal")

# Transformer block index in a layer name: ViT "blocks.N.", Llama/Qwen "layers.N.", T5 "block.N.".
_BLOCK_RE = re.compile(r"(?:^|\.)(?:blocks|block|layers|layer|h)\.(\d+)\.")


# ======================================================================================
# 1. Adapter operations
# ======================================================================================

def copy_to(tensors: Tensors, device="cpu") -> Tensors:
    """Detached float32 copies on `device`."""
    return {n: (A.detach().float().to(device).clone(), B.detach().float().to(device).clone())
            for n, (A, B) in tensors.items()}


def rank_of(tensors: Tensors) -> int:
    return next(iter(tensors.values()))[0].shape[0] if tensors else 0


def select_layers(names: Iterable[str], which: str = "last") -> List[str]:
    """The layers used for similarity: those of the last transformer block (Eq. 3), or "all"."""
    names = sorted(names)
    if which == "all":
        return names
    if which != "last":
        raise ValueError("which must be 'last' or 'all'")
    blocks = [int(m.group(1)) if (m := _BLOCK_RE.search(n)) else None for n in names]
    known = [b for b in blocks if b is not None]
    if not known:
        return names
    return [n for n, b in zip(names, blocks) if b == max(known)]


def prune_top_k(tensors: Tensors, k_ratio: float) -> Tensors:
    """Keep the top-k fraction of entries by magnitude, in A and in B separately (Eq. 5).

    An entry survives if |w| >= the k-th largest |w| of its matrix.
    """

    def prune(w: torch.Tensor) -> torch.Tensor:
        flat = w.flatten()
        k = int(k_ratio * flat.numel())
        if k <= 0:
            return torch.zeros_like(w)
        threshold = torch.topk(flat.abs(), k).values[-1]
        return w * (w.abs() >= threshold)

    return {n: (prune(A), prune(B)) for n, (A, B) in tensors.items()}


def concat(tensor_sets: Sequence[Tensors], scales: Optional[Sequence[float]] = None,
           pad_to_rank: Optional[int] = None) -> Tensors:
    """One adapter of rank sum(r_i) with delta W = sum_i scales[i] * B_i A_i (Eq. 6).

    [s_1 B_1, ..., s_n B_n] @ [A_1; ...; A_n] = sum_i s_i B_i A_i. With pad_to_rank, zero rows of A
    and zero columns of B are appended, which leaves delta W unchanged.
    """
    if not tensor_sets:
        raise ValueError("Need at least one adapter.")
    scales = [1.0] * len(tensor_sets) if scales is None else list(scales)
    if len(scales) != len(tensor_sets):
        raise ValueError("Need one scale per adapter.")
    out = {}
    for name in tensor_sets[0]:
        A = torch.cat([t[name][0] for t in tensor_sets], dim=0)
        B = torch.cat([t[name][1] * s for t, s in zip(tensor_sets, scales)], dim=1)
        if pad_to_rank is not None and pad_to_rank > A.shape[0]:
            pad = pad_to_rank - A.shape[0]
            A = torch.cat([A, A.new_zeros(pad, A.shape[1])], dim=0)
            B = torch.cat([B, B.new_zeros(B.shape[0], pad)], dim=1)
        out[name] = (A, B)
    return out


def deltas(tensors: Tensors, names: Iterable[str]) -> Dict[str, torch.Tensor]:
    """delta W = B @ A of the given layers."""
    return {n: tensors[n][1].float() @ tensors[n][0].float() for n in names}


def abs_cosine(d1: Dict[str, torch.Tensor], d2: Dict[str, torch.Tensor]) -> float:
    """Mean over shared layers of |cos(vec(dW1), vec(dW2))| (Eq. 3); 0 if nothing is comparable."""
    scores = []
    for name in sorted(d1.keys() & d2.keys()):
        v1, v2 = d1[name].flatten(), d2[name].flatten()
        n1, n2 = torch.linalg.vector_norm(v1), torch.linalg.vector_norm(v2)
        if not (torch.isfinite(n1) and torch.isfinite(n2)) or n1 < EPS or n2 < EPS:
            continue
        scores.append((torch.dot(v1, v2).abs() / (n1 * n2)).item())
    return float(np.mean(scores)) if scores else 0.0


def similarity(t1: Tensors, t2: Tensors, which: str = "last") -> float:
    """Eq. 3 between two adapters of any ranks."""
    names = select_layers(t1.keys() & t2.keys(), which)
    return abs_cosine(deltas(t1, names), deltas(t2, names)) if names else 0.0


def _f32(x: float) -> float:
    """Factors are trained as float32 parameters; keep them at that precision."""
    return float(np.float32(x))


# ======================================================================================
# 2. Grouping during training (Sec. 3.2)
# ======================================================================================

class TaskGroups:
    def __init__(
        self,
        num_tasks: int,
        max_groups: int = 2,
        top_k_ratio: float = 0.6,
        similarity_threshold: float = 0.03,
        grouping: str = "balanced",
        max_group_size: Optional[int] = None,
        similarity_layers: str = "last",
        orthogonality_grouping: bool = False,
        device="cpu",
        log: Callable[[str], None] = print,
    ):
        if grouping not in GROUPING_RULES:
            raise ValueError(f"grouping must be one of {GROUPING_RULES}")
        if similarity_layers not in ("last", "all"):
            raise ValueError("similarity_layers must be 'last' or 'all'")
        self.num_tasks = int(num_tasks)
        self.max_groups = int(max_groups)
        self.top_k_ratio = float(top_k_ratio)
        self.similarity_threshold = float(similarity_threshold)
        self.grouping = grouping
        self.max_group_size = int(max_group_size) if max_group_size else math.ceil(self.num_tasks / self.max_groups)
        self.similarity_layers = similarity_layers
        self.orthogonality_grouping = bool(orthogonality_grouping)   # Table 3 ablation
        self.device = device
        self.log = log

        self.task_loras: Dict[int, Tensors] = {}       # pruned adapters, concatenated into groups
        self.task_sim_loras: Dict[int, Tensors] = {}   # unpruned similarity layers
        self.task_alphas: Dict[int, float] = {}        # alpha_t at the end of task t
        self.groups: List[dict] = []                   # {"tasks": [...], "alpha": float}

    def add_task(self, task_id: int, tensors: Tensors, alpha: float) -> List[int]:
        """Store a finished task's adapter and factor, then place it. Returns the changed groups.

        The unpruned adapter's similarity layers are kept for Eq. 3; the top-k pruned adapter is
        what goes into a group.
        """
        tensors = copy_to(tensors, self.device)
        names = select_layers(tensors.keys(), self.similarity_layers)
        self.task_sim_loras[task_id] = {n: tensors[n] for n in names}
        self.task_loras[task_id] = prune_top_k(tensors, self.top_k_ratio)
        self.task_alphas[task_id] = _f32(alpha)

        self.log(f"Grouping task {task_id} (alpha={alpha:.4f}, max_group_size={self.max_group_size})")
        changed = sorted(set(self._place(task_id)))
        for group in self.groups:
            group["tasks"].sort()
        self.log("  groups now: " + "; ".join(f"{i}: {g['tasks']}" for i, g in enumerate(self.groups)))
        return changed

    # -- similarity --------------------------------------------------------------------

    def score_to_group(self, task_id: int, members: Sequence[int]) -> Optional[float]:
        """Similarity of a task's unpruned adapter to the other members of a group (None if none)."""
        others = [t for t in members if t != task_id]
        if not others:
            return None
        names = list(self.task_sim_loras[task_id].keys())
        group = None
        for t in others:
            d = deltas(self.task_loras[t], names)
            group = d if group is None else {n: group[n] + d[n] for n in names}
        return abs_cosine(deltas(self.task_sim_loras[task_id], names), group)

    def _closer(self, score: float, other: float) -> bool:
        """Similarity grouping prefers high scores; the orthogonality ablation, low ones."""
        return score < other if self.orthogonality_grouping else score > other

    def _passes_threshold(self, score: float) -> bool:
        if self.orthogonality_grouping:
            return score < self.similarity_threshold
        return score >= self.similarity_threshold

    def _ranked_groups(self, task_id, banned=frozenset()):
        """Indices of the allowed groups from closest to farthest, and their scores."""
        scores = {i: self.score_to_group(task_id, g["tasks"]) for i, g in enumerate(self.groups) if i not in banned}
        order = sorted(scores, key=lambda i: scores[i], reverse=not self.orthogonality_grouping)
        for i in order:
            self.log(f"  task {task_id} vs group {i} tasks={self.groups[i]['tasks']}: similarity={scores[i]:.6f}")
        return order, scores

    def _weakest_member(self, group):
        """The member least close to the rest of its group, with its score."""
        weakest, weakest_score = None, None
        for t in group["tasks"]:
            score = self.score_to_group(t, group["tasks"])
            if score is not None and (weakest is None or self._closer(weakest_score, score)):
                weakest, weakest_score = t, score
        return weakest, weakest_score

    # -- membership changes (Eq. 4) ------------------------------------------------------

    def _open_group(self, task_id):
        self.groups.append({"tasks": [task_id], "alpha": self.task_alphas[task_id]})
        self.log(f"  task {task_id} -> new group {len(self.groups) - 1}")
        return len(self.groups) - 1

    def _join(self, index, task_id):
        group = self.groups[index]
        n = len(group["tasks"])
        group["alpha"] = _f32(group["alpha"] + (self.task_alphas[task_id] - group["alpha"]) / (n + 1))
        group["tasks"].append(task_id)
        self.log(f"  task {task_id} -> group {index}")
        return index

    def _swap(self, index, old_task, new_task):
        group = self.groups[index]
        n = len(group["tasks"])
        group["alpha"] = _f32(group["alpha"] + (self.task_alphas[new_task] - self.task_alphas[old_task]) / n)
        group["tasks"].remove(old_task)
        group["tasks"].append(new_task)

    # -- placement rules -----------------------------------------------------------------

    def _place(self, task_id, banned=frozenset()):
        order, scores = self._ranked_groups(task_id, banned)
        can_open = len(self.groups) < self.max_groups
        if not order:                                    # no group allowed
            if can_open:
                return [self._open_group(task_id)]
            return [self._overflow(task_id, self._closest_any(task_id), "no group has room")]
        if can_open and not self._passes_threshold(scores[order[0]]):
            return [self._open_group(task_id)]
        if self.grouping == "main_text":
            return [self._join(order[0], task_id)]

        # balanced: try groups from closest to farthest; join one with room, or displace a member
        for i in order:
            if i != order[0] and can_open and not self._passes_threshold(scores[i]):
                break                                    # a new group beats one below the threshold
            group = self.groups[i]
            if len(group["tasks"]) < self.max_group_size:
                return [self._join(i, task_id)]
            weakest, weakest_score = self._weakest_member(group)
            if weakest is not None and self._closer(scores[i], weakest_score):
                self._swap(i, weakest, task_id)
                self.log(f"  task {task_id} -> group {i}, displacing task {weakest} "
                         f"(its similarity to the group {weakest_score:.6f} < {scores[i]:.6f})")
                return [i] + self._place(weakest, banned | {i})
        if can_open:
            return [self._open_group(task_id)]
        return [self._overflow(task_id, order[0], "every group is full")]

    def _closest_any(self, task_id):
        scores = {i: self.score_to_group(task_id, g["tasks"]) for i, g in enumerate(self.groups)}
        return sorted(scores, key=lambda i: scores[i], reverse=not self.orthogonality_grouping)[0]

    def _overflow(self, task_id, index, reason):
        """Only reachable if max_group_size * G_max < number of tasks."""
        self.log(f"  warning: {reason}; task {task_id} exceeds max_group_size in group {index}")
        return self._join(index, task_id)

    # -- group adapters and factors ------------------------------------------------------

    @property
    def task_to_group(self) -> Dict[int, int]:
        return {t: i for i, g in enumerate(self.groups) for t in g["tasks"]}

    def group_alphas(self) -> List[float]:
        return [g["alpha"] for g in self.groups]

    def set_group_alphas(self, alphas: Sequence[float]):
        """Write back the group factors after they were trained during a task (Eq. 2)."""
        for group, alpha in zip(self.groups, alphas):
            group["alpha"] = _f32(alpha)

    def group_tensors(self, index: int, scale: float = 1.0, pad_to_rank: Optional[int] = None) -> Tensors:
        """The group's adapter: its members' pruned adapters concatenated (Eq. 6)."""
        tasks = sorted(self.groups[index]["tasks"])
        return concat([self.task_loras[t] for t in tasks], scales=[scale] * len(tasks), pad_to_rank=pad_to_rank)

    def group_rank(self, index: int) -> int:
        return sum(rank_of(self.task_loras[t]) for t in self.groups[index]["tasks"])

    # -- persistence ---------------------------------------------------------------------

    def config(self) -> dict:
        return {
            "num_tasks": self.num_tasks, "max_groups": self.max_groups, "top_k_ratio": self.top_k_ratio,
            "similarity_threshold": self.similarity_threshold, "grouping": self.grouping,
            "max_group_size": self.max_group_size, "similarity_layers": self.similarity_layers,
            "orthogonality_grouping": self.orthogonality_grouping,
        }

    def state_dict(self) -> dict:
        return {
            "config": self.config(),
            "task_loras": {t: copy_to(v) for t, v in self.task_loras.items()},
            "task_sim_loras": {t: copy_to(v) for t, v in self.task_sim_loras.items()},
            "task_alphas": dict(self.task_alphas),
            "groups": [{"tasks": list(g["tasks"]), "alpha": g["alpha"]} for g in self.groups],
        }

    def load_state_dict(self, state: dict):
        self.task_loras = {int(t): copy_to(v, self.device) for t, v in state["task_loras"].items()}
        self.task_sim_loras = {int(t): copy_to(v, self.device) for t, v in state["task_sim_loras"].items()}
        self.task_alphas = {int(t): _f32(a) for t, a in state["task_alphas"].items()}
        self.groups = [{"tasks": list(g["tasks"]), "alpha": _f32(g["alpha"])} for g in state["groups"]]


# ======================================================================================
# 3. Final merge of the groups (Sec. 3.3)
# ======================================================================================

def scales_and_weights(alphas: Sequence[float], weighting: str = "normalized_alpha",
                       log: Callable[[str], None] = print) -> Tuple[List[float], List[float]]:
    """Per-group pre-scaling and merge weights.

    normalized_alpha: no pre-scaling, weights alpha_i / sum_j alpha_j (original code).
    paper_text: groups pre-scaled by alpha_i, equal weights 1/M (Sec. 3.3 as written).
    equal: no pre-scaling, equal weights 1/M (the learned factors are ignored).
    """
    m = len(alphas)
    if weighting == "paper_text":
        return list(alphas), [1.0 / m] * m
    if weighting == "equal":
        return [1.0] * m, [1.0 / m] * m
    if weighting != "normalized_alpha":
        raise ValueError(f"weighting must be one of {WEIGHTINGS}")
    total = sum(alphas)
    if abs(total) < EPS:
        log("  warning: group factors sum to ~0; using equal merge weights")
        return [1.0] * m, [1.0 / m] * m
    weights = [a / total for a in alphas]
    if any(w < 0 for w in weights):
        log(f"  warning: negative merge weights {weights}")
    return [1.0] * m, weights


def density_for(merge_type: str, density) -> float:
    """`density` is one number, or a mapping {merge type: density} (default 1)."""
    if isinstance(density, dict):
        return float(density.get(merge_type, 1.0))
    return float(density)


def same_rank_merge(tensor_sets: Sequence[Tensors], weights: Sequence[float], merge_type: str,
                    density: float, layer_order: Optional[Sequence[str]] = None) -> Tensors:
    """PEFT's same-rank add_weighted_adapter on adapters of equal rank with LoRA scaling 1.

    DARE draws its random masks from the global torch generator, layer by layer in `layer_order`
    (A before B), as PEFT does.
    """
    combination = "linear" if len(tensor_sets) == 1 else merge_type   # PEFT's rule for one adapter
    valid_weights = torch.tensor([math.sqrt(w * 1.0) for w in weights])
    names = list(layer_order) if layer_order is not None else list(tensor_sets[0].keys())
    merged = {}
    for name in names:
        parts = []
        for stack in ([s[name][0] for s in tensor_sets], [s[name][1] for s in tensor_sets]):
            if combination == "linear":
                parts.append(merge_utils.task_arithmetic(stack, valid_weights))
            elif combination == "ties":
                parts.append(merge_utils.ties(stack, valid_weights, density, "total"))
            elif combination == "dare_linear":
                parts.append(merge_utils.dare_linear(stack, valid_weights, density))
            elif combination == "dare_ties":
                parts.append(merge_utils.dare_ties(stack, valid_weights, density, "total"))
            elif combination == "magnitude_prune":
                parts.append(merge_utils.magnitude_prune(stack, valid_weights, density))
            else:
                raise ValueError(f"{merge_type!r} is not a same-rank merge")
        merged[name] = (parts[0], parts[1])
    return merged


def magmax(tensor_sets: Sequence[Tensors], factors: Sequence[float], rank: int) -> Tensors:
    """Largest-magnitude entry per weight across the factor-weighted updates, then rank-`rank` SVD."""
    merged = {}
    with torch.no_grad():
        for name in tensor_sets[0]:
            stacked = torch.stack([f * (t[name][1].float() @ t[name][0].float()) for t, f in zip(tensor_sets, factors)])
            delta = stacked.gather(0, stacked.abs().argmax(dim=0, keepdim=True)).squeeze(0)
            U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
            root = S[:rank].sqrt()
            merged[name] = (root[:, None] * Vh[:rank], U[:, :rank] * root[None, :])
    return merged


def merge_groups(groups: TaskGroups, merge_type: str, weighting: str = "normalized_alpha", density=0.5,
                 layer_order: Optional[Sequence[str]] = None, log: Callable[[str], None] = print) -> Tensors:
    """Concatenate each group (Eq. 6), then merge the groups into one adapter with LoRA scaling 1."""
    if merge_type not in TENSOR_MERGES:
        raise ValueError(f"merge_type must be one of {TENSOR_MERGES} (SVD merges need PEFT)")
    valid = [i for i, g in enumerate(groups.groups) if g["tasks"]]
    if not valid:
        raise ValueError("No groups to merge.")
    alphas = [groups.groups[i]["alpha"] for i in valid]
    scales, weights = scales_and_weights(alphas, weighting, log)
    ranks = [groups.group_rank(i) for i in valid]
    for i, a, w, r in zip(valid, alphas, weights, ranks):
        log(f"  group tasks={groups.groups[i]['tasks']} rank={r} alpha={a:.4f} merge weight={w:.4f}")

    if merge_type == "exact":
        return concat([groups.group_tensors(i) for i in valid], scales=[s * w for s, w in zip(scales, weights)])
    if merge_type == "magmax":   # equal factors give plain MagMax on the group updates
        return magmax([groups.group_tensors(i) for i in valid],
                      [len(valid) * s * w for s, w in zip(scales, weights)], max(ranks))
    if len(set(ranks)) > 1:
        log(f"  warning: unequal group ranks {ranks}; zero-padding to rank {max(ranks)}")
    sets = [groups.group_tensors(i, scale=s, pad_to_rank=max(ranks)) for i, s in zip(valid, scales)]
    return same_rank_merge(sets, weights, merge_type, density_for(merge_type, density), layer_order)


# ======================================================================================
# 4. HAMCore: what a training framework keeps between tasks
# ======================================================================================

class HAMCore(TaskGroups):
    """TaskGroups plus how the groups are merged at the end; can be saved between processes."""

    def __init__(self, *args, merge_weighting: str = "normalized_alpha", merge_density=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        if merge_weighting not in WEIGHTINGS:
            raise ValueError(f"merge_weighting must be one of {WEIGHTINGS}")
        self.merge_weighting = merge_weighting
        self.merge_density = merge_density

    def merge(self, merge_type: str, layer_order: Optional[Sequence[str]] = None) -> Tensors:
        """The final merge (Sec. 3.3) as {layer: (A, B)} with LoRA scaling 1."""
        return merge_groups(self, merge_type, self.merge_weighting, self.merge_density, layer_order, self.log)

    def config(self) -> dict:
        return {**super().config(), "merge_weighting": self.merge_weighting, "merge_density": self.merge_density}

    @classmethod
    def from_state_dict(cls, state: dict, log: Callable[[str], None] = print, device="cpu") -> "HAMCore":
        core = cls(**state["config"], log=log, device=device)
        core.load_state_dict(state)
        return core
