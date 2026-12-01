"""HAM: Hierarchical Adapters Merging for Scalable Continual Learning (vision experiments).

Reconstruction of the method in
    E. N. Coleman*, L. Quarantiello*, S. Mukherjee, J. Hurtado, V. Lomonaco,
    "HAM: Hierarchical Adapter Merging for Scalable Continual Learning",
    arXiv:2509.13211 v1-v3 (Sep 2025).

The original HAM code was lost. HAM's logic on plain tensors (pruning, similarity, grouping, merges)
is ham.core, shared with the language-model experiments; this file trains and evaluates HAM on a
ViT with PEFT LoRA adapters:

    task training    a new LoRA adapter and factor alpha_t per task, next to the frozen group
                     adapters weighted by their trainable factors alpha_G (Eq. 2)
    grouping         every task adapter pruned to its top-k% weights (Eq. 5) and assigned by |cos|
                     similarity on the last LoRA layer (Eq. 3) to one of G_max balanced groups; a
                     closer newcomer displaces a full group's least similar member
    group adapters   concatenation of the members' pruned adapters (Eq. 6), rebuilt when the
                     members change; group factor = mean of the members' factors (Eq. 4)
    final merge      linear / TIES / DARE-TIES of the groups (Table 6), weighted by the learned
                     factors normalised to sum to 1

RECOVERY.md lists every choice made where the paper is silent.

Credit: the task-training loop, the evaluation and the PEFT adapter helpers below are adapted from
the public code of GLAM (Grouped LoRA Adapter Merging; Testa et al., CoLLAs 2026;
https://github.com/atlas-luiss/GLAM, commit 27ad511), which was built on the original HAM code.
The data, config and performance-monitoring utilities in ham.utils come from the same code.
"""

import os
import tempfile
import time
from copy import deepcopy
from dataclasses import dataclass, field, fields
from typing import Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from tabulate import tabulate
from torch.utils.data import DataLoader
from tqdm import tqdm

from .. import core
from ..core import ALL_MERGES, GROUPING_RULES, SAME_RANK_MERGES, WEIGHTINGS, TaskGroups, Tensors
from ..models.ranpac import RanPACHead
from ..utils.config import get_num_tasks, resolve_device
from ..utils.performance_monitor import PerformanceMonitor


# ======================================================================================
# Settings: the `active_method` section of a config
# ======================================================================================

@dataclass
class HAMSettings:
    """HAM's options."""

    # Adapters and grouping during training (Sec. 3.2)
    rank: int                                              # LoRA rank of each task adapter
    num_groups: int                                        # G_max
    top_k_ratio: float = 0.6                               # k: fraction of weights kept (Eq. 5)
    similarity_threshold: float = 0.03                     # tau_sim
    grouping: str = "balanced"                             # or "main_text" (Sec. 3.2.2 as written)
    max_group_size: Optional[int] = None                   # None: ceil(num_tasks / num_groups)
    similarity_layers: str = "last"                        # Eq. 3 uses the last LoRA layer; or "all"
    orthogonality_grouping: bool = False                   # True: the Table 3 ablation
    feature_dim: Optional[int] = None                      # None: the backbone's num_features

    # Final merge of the groups (Sec. 3.3): linear, TIES and DARE-TIES are the paper's (Table 6);
    # ham.core.ALL_MERGES lists the others. Extra merges are scored after the same training run.
    final_merge_type: str = "linear"
    extra_final_merges: list = field(default_factory=list)
    final_merge_density: Union[float, dict] = 1.0          # TIES / DARE density, or {merge: density}
    merge_weighting: str = "normalized_alpha"              # or "paper_text" (Sec. 3.3 as written)

    # Not part of HAM
    ranpac_head: bool = False                              # also score with a RanPAC head
    ranpac_proj_dim: int = 10000
    ranpac_features: str = "merged"                        # statistics from the merged-so-far model, or "pre_merge"
    ranpac_device: str = "cpu"

    @classmethod
    def from_config(cls, method_config: dict) -> "HAMSettings":
        """Read the known keys; missing or null keys keep their defaults."""
        for key in ("rank", "num_groups"):
            if method_config.get(key) is None:
                raise ValueError(f"active_method.{key} is required.")
        known = {f.name for f in fields(cls)}
        settings = cls(**{k: v for k, v in method_config.items() if k in known and v is not None})
        settings.rank = int(settings.rank)
        settings.num_groups = int(settings.num_groups)
        settings.top_k_ratio = float(settings.top_k_ratio)
        settings.similarity_threshold = float(settings.similarity_threshold)
        settings.orthogonality_grouping = bool(settings.orthogonality_grouping)
        settings.extra_final_merges = list(settings.extra_final_merges)
        if settings.num_groups < 1:
            raise ValueError("active_method.num_groups must be at least 1.")
        if not 0.0 <= settings.top_k_ratio <= 1.0:
            raise ValueError("active_method.top_k_ratio must be in [0, 1].")
        for name, value, allowed in (
            ("final_merge_type", settings.final_merge_type, ALL_MERGES),
            *[("extra_final_merges", m, ALL_MERGES) for m in settings.extra_final_merges],
            ("merge_weighting", settings.merge_weighting, WEIGHTINGS),
            ("grouping", settings.grouping, GROUPING_RULES),
            ("similarity_layers", settings.similarity_layers, ("last", "all")),
            ("ranpac_features", settings.ranpac_features, ("merged", "pre_merge")),
        ):
            if value not in allowed:
                raise ValueError(f"active_method.{name} must be one of {allowed}, got {value!r}.")
        return settings


# ======================================================================================
# PEFT adapters on the ViT <-> HAM's plain tensors {layer: (A, B)}
# ======================================================================================
# The paper's placement: LoRA on the fused qkv projections, lora_alpha = rank (scaling 1),
# dropout 0.1.

TARGET_MODULES = ["qkv"]
LORA_DROPOUT = 0.1


def new_lora(base_model, rank: int):
    """A new trainable LoRA adapter of rank `rank` on a copy of the backbone."""
    config = LoraConfig(r=rank, lora_alpha=rank, target_modules=TARGET_MODULES, lora_dropout=LORA_DROPOUT,
                        bias="none")
    return get_peft_model(deepcopy(base_model), config)


def lora_modules(model) -> dict:
    """{layer name: LoRA layer} of the model's "default" adapter."""
    return {
        name: module
        for name, module in model.named_modules()
        if hasattr(module, "lora_A") and hasattr(module, "lora_B") and "default" in module.lora_A
    }


def lora_rank(model) -> int:
    modules = lora_modules(model)
    return next(iter(modules.values())).lora_A["default"].weight.shape[0] if modules else 0


def delta_w(module) -> torch.Tensor:
    """Weight update of one LoRA layer: scaling * B @ A."""
    A = module.lora_A["default"].weight.float()
    B = module.lora_B["default"].weight.float()
    return module.scaling["default"] * (B @ A)


def to_tensors(model) -> Tensors:
    """Copies of the LoRA weights as {layer: (A, B)}, with the LoRA scaling folded into B."""
    tensors = {}
    with torch.no_grad():
        for name, module in lora_modules(model).items():
            A = module.lora_A["default"].weight.detach().clone()
            B = (module.lora_B["default"].weight.detach() * module.scaling["default"]).clone()
            tensors[name] = (A, B)
    return tensors


def from_tensors(base_model, device, tensor_sets: Sequence[Tensors], scales: Optional[Sequence[float]] = None,
                 pad_to_rank: Optional[int] = None):
    """A frozen PEFT model whose adapter concatenates `tensor_sets` (Eq. 6).

    The adapter has rank sum(r_i) (or pad_to_rank, with zero padding) and
    delta W = sum_i scales[i] * B_i A_i.
    """
    if scales is None:
        scales = [1.0] * len(tensor_sets)
    if len(scales) != len(tensor_sets) or not tensor_sets:
        raise ValueError("Need one scale per adapter and at least one adapter.")
    names = set(tensor_sets[0])
    for tensors in tensor_sets[1:]:
        names &= set(tensors)
    if not names:
        raise ValueError("Adapters share no LoRA layers.")
    any_name = next(iter(names))
    concat_rank = sum(tensors[any_name][0].shape[0] for tensors in tensor_sets)
    total_rank = max(concat_rank, pad_to_rank or 0)

    model = new_lora(base_model, total_rank).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    with torch.no_grad():
        for name, target in lora_modules(model).items():
            if name not in names:
                continue
            a_weight = target.lora_A["default"].weight
            b_weight = target.lora_B["default"].weight
            a_cat = torch.cat([tensors[name][0] for tensors in tensor_sets], dim=0)
            b_cat = torch.cat([tensors[name][1] * scale for tensors, scale in zip(tensor_sets, scales)], dim=1)
            if total_rank > concat_rank:
                pad = total_rank - concat_rank
                a_cat = torch.cat([a_cat, a_cat.new_zeros(pad, a_cat.shape[1])], dim=0)
                b_cat = torch.cat([b_cat, b_cat.new_zeros(b_cat.shape[0], pad)], dim=1)
            a_weight.data = a_cat.to(dtype=a_weight.dtype, device=a_weight.device)
            b_weight.data = (b_cat / target.scaling["default"]).to(dtype=b_weight.dtype, device=b_weight.device)
    return model


def keep_only_adapter(peft_model, name: str):
    """Copy adapter `name` into "default" and delete every other adapter, so the model has exactly
    one adapter, "default", whose rank must already match."""
    with torch.no_grad():
        for _, m in peft_model.named_modules():
            if not (hasattr(m, "lora_A") and hasattr(m, "lora_B")) or name not in m.lora_A:
                continue
            m.lora_A["default"].weight.data.copy_(m.lora_A[name].weight.data)
            m.lora_B["default"].weight.data.copy_(m.lora_B[name].weight.data)
            for attr in ("scaling", "lora_alpha", "r", "lora_dropout"):   # PEFT's per-adapter metadata
                if hasattr(m, attr) and name in getattr(m, attr):
                    getattr(m, attr)["default"] = getattr(m, attr)[name]
        for other in [k for k in peft_model.peft_config if k != "default"]:
            for _, m in peft_model.named_modules():
                for attr in ("lora_A", "lora_B"):
                    if hasattr(m, attr) and other in getattr(m, attr):
                        del getattr(m, attr)[other]
                for attr in ("lora_dropout", "scaling", "r", "lora_alpha"):
                    if isinstance(getattr(m, attr, None), dict):
                        getattr(m, attr).pop(other, None)
            peft_model.peft_config.pop(other, None)
    peft_model.set_adapter("default")
    return peft_model


def count_parameters(module, trainable_only: bool = True) -> int:
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters() if not trainable_only or p.requires_grad)


def param_counts(model):
    """Total and non-zero LoRA weights (pruned weights are zeros)."""
    total = nonzero = 0
    for module in lora_modules(model).values():
        for weight in (module.lora_A["default"].weight, module.lora_B["default"].weight):
            total += weight.numel()
            nonzero += int(torch.count_nonzero(weight).item())
    return total, nonzero


# ======================================================================================
# Final merge of the groups into one PEFT adapter (Sec. 3.3)
# ======================================================================================

def merge_groups(task_groups: TaskGroups, merge_type: str, weighting: str, density, base_model, device, log=print):
    """Concatenate each group (Eq. 6) and merge the groups into one frozen PEFT model.

    Same-rank and SVD merges go through PEFT's add_weighted_adapter, as in the original code;
    "exact" and "magmax" use ham.core's tensor versions.
    """
    valid = [i for i, g in enumerate(task_groups.groups) if g["tasks"]]
    if not valid:
        log("No groups to merge.")
        return None
    alphas = [task_groups.groups[i]["alpha"] for i in valid]
    scales, weights = core.scales_and_weights(alphas, weighting, log)
    ranks = [task_groups.group_rank(i) for i in valid]
    for i, a, w, r in zip(valid, alphas, weights, ranks):
        log(f"  group tasks={task_groups.groups[i]['tasks']} rank={r} alpha={a:.4f} merge weight={w:.4f}")

    if merge_type == "exact":   # delta W = sum_i w_i s_i B_Gi A_Gi exactly; rank = sum of group ranks
        group_sets = [task_groups.group_tensors(i) for i in valid]
        return from_tensors(base_model, device, group_sets, scales=[s * w for s, w in zip(scales, weights)])
    if merge_type == "magmax":   # equal factors give plain MagMax on the group updates
        factors = [len(valid) * s * w for s, w in zip(scales, weights)]
        merged = core.magmax([task_groups.group_tensors(i) for i in valid], factors, max(ranks))
        return from_tensors(base_model, device, [merged])

    # PEFT: same-rank merges combine the A and B matrices separately and keep the rank of one group
    # (r_merged = m * r in Sec. 3.3), zero-padding unequal groups; SVD merges combine the full
    # updates and compress back to the largest group rank.
    merged_rank = max(ranks)
    same_rank = merge_type in SAME_RANK_MERGES
    if same_rank and len(set(ranks)) > 1:
        log(f"  warning: unequal group ranks {ranks}; zero-padding to rank {merged_rank}")
    # The host's "default" adapter must already have the merged rank, because keep_only_adapter
    # copies the merged weights into it in place.
    host = new_lora(base_model, merged_rank).to(device)
    with tempfile.TemporaryDirectory() as tmp:
        names = []
        for i, scale in zip(valid, scales):
            members = [task_groups.task_loras[t] for t in task_groups.groups[i]["tasks"]]
            scaled = from_tensors(base_model, device, members, scales=[scale] * len(members),
                                  pad_to_rank=merged_rank if same_rank else None)
            path = os.path.join(tmp, f"group_{i}")
            scaled.save_pretrained(path)
            host.load_adapter(path, adapter_name=f"group_{i}")
            names.append(f"group_{i}")
            del scaled
        kwargs = {"density": core.density_for(merge_type, density), "majority_sign_method": "total"}
        if not same_rank:
            kwargs["svd_rank"] = merged_rank
        host.add_weighted_adapter(adapters=names, weights=list(weights), adapter_name="merged",
                                  combination_type=merge_type, **kwargs)
        host.set_adapter("merged")
        host = keep_only_adapter(host, "merged")
    host.eval()
    for p in host.parameters():
        p.requires_grad = False
    return host


# ======================================================================================
# The HAM method
# ======================================================================================

class HAM:
    """Hierarchical Adapters Merging (HAM) for class-incremental learning."""

    def __init__(self, base_model, config):
        self.config = config
        self.device = resolve_device(config.get("device"))
        print(f"Using device: {self.device}")
        self.base_model = base_model.to(self.device)
        self.num_tasks = get_num_tasks(config)
        self.num_classes = config["num_classes"]
        self.settings = HAMSettings.from_config(config["active_method"])
        self.seed = int(config.get("seed", 0))
        self.batch_size = config["training"]["batch_size"]

        # Linear head on the backbone features; each task trains it on that task's classes only.
        self.feature_dim = int(self.settings.feature_dim or getattr(base_model, "num_features", 768))
        self.classifier = nn.Linear(self.feature_dim, self.num_classes).to(self.device)
        self.criterion = nn.CrossEntropyLoss()

        # task_groups (ham.core) records every task's adapter and the groups; self.groups mirrors
        # it with a PEFT adapter and a trainable factor per group, for the forward passes.
        s = self.settings
        self.task_groups = TaskGroups(
            num_tasks=self.num_tasks, max_groups=s.num_groups, top_k_ratio=s.top_k_ratio,
            similarity_threshold=s.similarity_threshold, grouping=s.grouping,
            max_group_size=s.max_group_size, similarity_layers=s.similarity_layers,
            orthogonality_grouping=s.orthogonality_grouping, device=self.device,
        )
        self.groups = []
        self.task_to_group = {}
        self.seen_classes = set()
        self.task_classes = {}
        self.merged_model = None

        self.accuracy_matrix = np.zeros((self.num_tasks, self.num_tasks))
        self.performance_monitor = PerformanceMonitor(device=self.device)
        self.merged_accuracies = self.final_groups = self.forgetting = self.merge_comparison = None

        self.ranpac = None
        if s.ranpac_head:
            self.ranpac = RanPACHead(num_classes=self.num_classes, proj_dim=s.ranpac_proj_dim,
                                     seed=self.seed, stats_device=s.ranpac_device)

    # -- forward passes (Eq. 2) ---------------------------------------------------------------

    def _with_groups(self, x, base_out):
        """Backbone features plus each frozen group adapter's update, weighted by its factor."""
        out = base_out
        for group in self.groups:
            if group.get("adapter") is None:
                continue
            with torch.no_grad():
                g_out = group["adapter"](x)
            out = out + group["alpha_param"].to(self.device) * (g_out - base_out)
        return out

    @torch.amp.autocast("cuda")
    def forward_train(self, x, task_adapter, task_alpha_param):
        """Training features: backbone + groups + the current task's adapter (Eq. 2)."""
        with torch.no_grad():
            base_out = self.base_model(x)
        out = self._with_groups(x, base_out)
        out = out + task_alpha_param.to(self.device) * (task_adapter(x) - base_out)
        return out.float()

    @torch.amp.autocast("cuda")
    def forward_eval(self, x):
        """Features from the backbone and the current group adapters."""
        with torch.no_grad():
            base_out = self.base_model(x)
        return self._with_groups(x, base_out).float()

    @torch.amp.autocast("cuda")
    def forward_merged(self, x):
        """Features with the final merged adapter."""
        if self.merged_model is None:
            raise ValueError("Merged model not available. Call perform_final_merge() first.")
        return self.merged_model(x)

    # -- training one task --------------------------------------------------------------------

    def _mask_to(self, logits, classes):
        """Logits with every class outside `classes` set to -inf."""
        keep = torch.tensor(classes, dtype=torch.int64, device=self.device)
        others = torch.ones(self.num_classes, dtype=torch.bool, device=self.device)
        others[keep] = False
        others = torch.arange(self.num_classes, device=self.device)[others]
        return logits.index_fill(dim=1, index=others, value=float("-inf"))

    def train_task(self, train_loader, task_id, current_classes):
        """Train a new adapter, its factor, the group factors and the head on one task, then group it."""
        print(f"\n{'='*50}")
        print(f"Training Task {task_id}")
        print(f"Current classes: {current_classes}")
        train_start_idx = self.performance_monitor.get_training_snapshot()

        with self.performance_monitor.monitor_training():
            new_adapter = new_lora(self.base_model, self.settings.rank)
            new_alpha = nn.Parameter(torch.ones(1).to(self.device))
            adapter_params = count_parameters(new_adapter, trainable_only=False)
            adapter_trainable = count_parameters(new_adapter, trainable_only=True)
            print(f"Task {task_id} adapter params: total={adapter_params:,}, trainable={adapter_trainable:,}")

            new_adapter.train()
            self.seen_classes.update(current_classes)
            for group in self.groups:
                if group.get("adapter") is not None:
                    group["adapter"].eval()
                    for p in group["adapter"].parameters():
                        p.requires_grad = False
                group["alpha_param"].requires_grad = True

            trainable = [
                {"params": new_adapter.parameters()},
                {"params": self.classifier.parameters()},
                {"params": [new_alpha]},
            ]
            group_alphas = [g["alpha_param"] for g in self.groups if g.get("alpha_param") is not None]
            if group_alphas:
                trainable.append({"params": group_alphas})
            optimizer = torch.optim.Adam(trainable, lr=self.config["training"]["lr"],
                                         weight_decay=self.config["training"].get("weight_decay", 0))
            metrics = {"loss": [], "accuracy": [], "alpha": []}

            for epoch in tqdm(range(self.config["training"]["epochs"]), desc=f"Task {task_id} Training"):
                epoch_loss = 0
                correct = total = 0
                for inputs, targets, _ in train_loader:
                    inputs, targets = inputs.to(self.device), targets.to(self.device)
                    logits = self.classifier(self.forward_train(inputs, new_adapter, new_alpha))
                    logits = self._mask_to(logits, current_classes)   # current task's classes only
                    loss = self.criterion(logits, targets)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    total += targets.size(0)
                    correct += logits.max(1)[1].eq(targets).sum().item()
                    epoch_loss += loss.item()

                metrics["loss"].append(epoch_loss / len(train_loader))
                metrics["accuracy"].append(100.0 * correct / total)
                metrics["alpha"].append(new_alpha.item())
                print(f"Epoch {epoch}: Loss: {metrics['loss'][-1]:.4f}, Accuracy: {metrics['accuracy'][-1]:.2f}%, "
                      f"Alpha: {metrics['alpha'][-1]:.4f}")

        with self.performance_monitor.monitor_training():
            self._assign_to_group(task_id, new_adapter, new_alpha.item())

        if self.ranpac is not None:   # statistics in the representation after grouping
            stats_loader = DataLoader(train_loader.dataset, batch_size=self.batch_size, shuffle=False)
            with self.performance_monitor.monitor_training():
                self._ranpac_update(stats_loader)

        result = {
            "loss": np.mean(metrics["loss"]),
            "accuracy": np.mean(metrics["accuracy"]),
            "alpha": metrics["alpha"][-1],
            "task_adapter_params": adapter_params,
            "task_adapter_trainable_params": adapter_trainable,
        }
        result.update(self.performance_monitor.summarize_training_since(train_start_idx) or {})
        return result

    # -- grouping after each task (Sec. 3.2) ----------------------------------------------------

    def _assign_to_group(self, task_id, adapter, alpha_value):
        """Store the task's adapter and factor, (re)assign groups, rebuild the changed groups."""
        adapter.eval()
        for p in adapter.parameters():
            p.requires_grad = False
        self._pull_group_alphas()   # the group factors were trained during this task (Eq. 2)
        changed = self.task_groups.add_task(task_id, to_tensors(adapter), alpha_value)
        self._sync_groups(changed)

    def _pull_group_alphas(self):
        self.task_groups.set_group_alphas([g["alpha_param"].item() for g in self.groups])

    def _sync_groups(self, changed):
        """Mirror task_groups into the group records (PEFT adapter, trainable factor).

        The adapter of each changed group is rebuilt as the concatenation of its members (Eq. 6),
        in group order.
        """
        for i, group in enumerate(self.task_groups.groups):
            if i == len(self.groups):
                alpha = nn.Parameter(torch.tensor([group["alpha"]], device=self.device))
                self.groups.append({"tasks": [], "alpha_param": alpha, "adapter": None, "size": 0, "rank": 0})
            record = self.groups[i]
            record["alpha_param"].data.fill_(group["alpha"])
            if i in changed:
                record["tasks"] = list(group["tasks"])
                members = [self.task_groups.task_loras[t] for t in group["tasks"]]
                record["adapter"] = from_tensors(self.base_model, self.device, members)
                record["size"] = len(group["tasks"])
                record["rank"] = lora_rank(record["adapter"])
        self.task_to_group = self.task_groups.task_to_group

    # -- evaluation ---------------------------------------------------------------------------

    @staticmethod
    def _topk_correct(logits, targets, topk=(4, 8)):
        _, pred = torch.topk(logits, k=min(max(topk), logits.size(1)), dim=1)
        correct = pred.t().eq(targets.view(1, -1))
        return {k: correct[:min(k, logits.size(1))].any(dim=0).float().sum().item() for k in topk}

    def evaluate(self, test_loader, task_id, eval_task_id):
        """Class-incremental accuracy on one task with the current groups, over all classes seen so far."""
        infer_start_idx = self.performance_monitor.get_inference_snapshot()
        with self.performance_monitor.monitor_inference():
            self.base_model.eval()
            correct = top4 = top8 = total = 0
            losses = []
            with torch.no_grad():
                for inputs, targets, _ in tqdm(test_loader, desc=f"Evaluating Task {eval_task_id}"):
                    inputs, targets = inputs.to(self.device), targets.to(self.device)
                    outputs = self._mask_to(self.classifier(self.forward_eval(inputs)), sorted(self.seen_classes))
                    losses.append(self.criterion(outputs, targets).item())
                    total += targets.size(0)
                    correct += outputs.max(1)[1].eq(targets).sum().item()
                    topk = self._topk_correct(outputs, targets)
                    top4 += topk[4]
                    top8 += topk[8]

        accuracy = 100.0 * correct / total
        self.accuracy_matrix[task_id][eval_task_id] = accuracy
        result = {"accuracy": accuracy, "top4_accuracy": 100.0 * top4 / total,
                  "top8_accuracy": 100.0 * top8 / total, "loss": sum(losses) / len(losses)}
        result.update(self.performance_monitor.summarize_inference_since(infer_start_idx) or {})
        return result

    def evaluate_merged_model(self, test_loader, eval_task_id):
        """Accuracy on one task with the merged model."""
        infer_start_idx = self.performance_monitor.get_inference_snapshot()
        if self.merged_model is None:
            raise ValueError("Merged model not available. Call perform_final_merge() first.")
        with self.performance_monitor.monitor_inference():
            self.merged_model.eval()
            correct = total = 0
            losses = []
            start = time.time()
            with torch.no_grad():
                for inputs, targets, _ in tqdm(test_loader, desc=f"Merged Model - Task {eval_task_id}"):
                    inputs, targets = inputs.to(self.device), targets.to(self.device)
                    outputs = self.classifier(self.forward_merged(inputs))
                    losses.append(self.criterion(outputs, targets).item())
                    total += targets.size(0)
                    correct += outputs.max(1)[1].eq(targets).sum().item()
            inference_time = time.time() - start

        result = {"accuracy": 100.0 * correct / total, "loss": sum(losses) / len(losses),
                  "inference_time": inference_time}
        stats = self.performance_monitor.summarize_inference_since(infer_start_idx)
        if stats:
            result["inference_gpu_memory_gb"] = stats["inference_gpu_memory_gb"]
        return result

    def _features(self, model, x):
        """Backbone features of a merged model, with mixed precision on GPU (as in forward_merged)."""
        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            return model(x).float()

    @torch.no_grad()
    def _accuracies(self, model, scenario, head):
        """Per-task test accuracy (%) of a merged model with the linear head or the RanPAC head."""
        logits_fn = self.ranpac.logits if head == "ranpac" else self.classifier
        model.eval()
        accuracies = []
        for task_id in range(self.num_tasks):
            loader = DataLoader(scenario.test_stream[task_id].dataset, batch_size=self.batch_size)
            correct = total = 0
            for inputs, targets, _ in loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                correct += (logits_fn(self._features(model, inputs)).argmax(dim=1) == targets).sum().item()
                total += targets.numel()
            accuracies.append(100.0 * correct / total)
        return accuracies

    # -- final merge (Sec. 3.3) ---------------------------------------------------------------

    def perform_final_merge(self, scenario=None):
        print("\n" + "=" * 60)
        print(f"HAM POST-TRAINING: CONCATENATE GROUPS, THEN MERGE ({self.settings.final_merge_type})")
        print("=" * 60)
        self.merged_model = self._merge_groups(self.settings.final_merge_type)
        if self.merged_model is not None:
            print(f"Final rank = {lora_rank(self.merged_model)}")
        print("=" * 60)

    def _merge_groups(self, merge_type):
        """The groups merged with `merge_type`, as a frozen PEFT model.

        Runs on its own random state seeded by the run's seed, so DARE's masks depend only on the
        seed and building merged models never changes the random numbers used elsewhere.
        """
        self._pull_group_alphas()
        with torch.random.fork_rng(devices=self._cuda_devices()):
            torch.manual_seed(self.seed)
            return merge_groups(self.task_groups, merge_type, self.settings.merge_weighting,
                                self.settings.final_merge_density, self.base_model, self.device)

    # -- the experiment -------------------------------------------------------------------------

    def run_experiment(self, scenario):
        """Train on every task, merge the groups, then score the merged model and every extra merge."""
        results = []
        self.performance_monitor.reset_metrics()
        print("\n" + "=" * 60 + "\nSTARTING HAM EXPERIMENT\n" + "=" * 60)

        for task_id, experience in enumerate(scenario.train_stream):
            print(f"\n{'='*20} Task {task_id} {'='*20}")
            current_classes = list(experience.classes_in_this_experience)
            print(f"Classes in task {task_id}: {current_classes}")
            self.task_classes[task_id] = current_classes

            train_loader = DataLoader(experience.dataset, batch_size=self.batch_size, shuffle=True)
            train_metrics = self.train_task(train_loader, task_id, current_classes)

            task_results = []
            for eval_task_id in range(task_id + 1):
                test_loader = DataLoader(scenario.test_stream[eval_task_id].dataset, batch_size=self.batch_size)
                m = self.evaluate(test_loader, task_id, eval_task_id)
                task_results.append({"eval_task_id": eval_task_id, "accuracy": m["accuracy"],
                                     "top4_accuracy": m["top4_accuracy"], "top8_accuracy": m["top8_accuracy"],
                                     "loss": m["loss"], "inference_time": m.get("inference_time", 0),
                                     "inference_gpu_memory": m.get("inference_gpu_memory_gb", 0)})
            print(f"\nTop-k results after training task {task_id}:")
            for r in task_results:
                print(f"  Eval task {r['eval_task_id']}: Top-1 = {r['accuracy']:.2f}% | "
                      f"Top-4 = {r['top4_accuracy']:.2f}% | Top-8 = {r['top8_accuracy']:.2f}%")
            self.print_evaluation_grid(task_id)
            results.append({"task_id": task_id, "train_metrics": train_metrics, "eval_metrics": task_results})

        print("\n" + "=" * 60 + "\nCREATING MERGED MODEL\n" + "=" * 60)
        before = self._count_parameters_before_merge()
        print(f"Parameter count before merge: total={before['total_params']:,}, base={before['base_params']:,}, "
              f"classifier={before['classifier_params']:,}, group_adapters={before['group_adapter_params']:,}, "
              f"alphas={before['alpha_params']:,}")
        self.perform_final_merge()
        after = self._count_parameters_after_merge()
        print(f"Parameter count after merge: total={after['total_params']:,}, "
              f"merged_model={after['merged_params']:,}, classifier={after['classifier_params']:,}")

        print("\n" + "=" * 60 + "\nEVALUATING MERGED MODEL\n" + "=" * 60)
        start = time.time()
        merged_results = []
        for task_id in range(self.num_tasks):
            test_loader = DataLoader(scenario.test_stream[task_id].dataset, batch_size=self.batch_size)
            pre_merge = self.accuracy_matrix[self.num_tasks - 1][task_id]
            m = self.evaluate_merged_model(test_loader, task_id)
            merged_results.append({"task_id": task_id, "pre_merge_acc": pre_merge, "merged_acc": m["accuracy"],
                                   "accuracy_diff": m["accuracy"] - pre_merge, "inference_time": m["inference_time"],
                                   "inference_gpu_memory_gb": m.get("inference_gpu_memory_gb", 0)})
            print(f"Task {task_id} - Pre-merge: {pre_merge:.2f}%, Merged: {m['accuracy']:.2f}%, "
                  f"Diff: {m['accuracy'] - pre_merge:+.2f}%, Inference: {m['inference_time']:.4f}s")
        avg_pre = np.mean([r["pre_merge_acc"] for r in merged_results])
        avg_merged = np.mean([r["merged_acc"] for r in merged_results])
        print("\nMERGED MODEL SUMMARY:")
        print(f"Accuracy - Pre-merge: {avg_pre:.2f}%, Merged: {avg_merged:.2f}%, Diff: {avg_merged - avg_pre:+.2f}%")
        print(f"Inference - Avg time: {np.mean([r['inference_time'] for r in merged_results]):.4f}s/task")
        print(f"Final Evaluation - Total time: {time.time() - start:.4f}s")

        self.performance_stats = self.performance_monitor.get_all_stats()
        self.merged_accuracies = np.asarray([r["merged_acc"] for r in merged_results], dtype=np.float32)
        self.final_groups = [{"group_id": i, "size": g["size"], "alpha": g["alpha_param"].data.item(),
                              "tasks": g["tasks"]} for i, g in enumerate(self.groups)]
        self.forgetting = self.calculate_forgetting()
        results += [{"phase": "performance", "metrics": self.performance_stats},
                    {"phase": "merged", "results": merged_results},
                    {"phase": "groups", "final_groups": self.final_groups, "forgetting": self.forgetting}]

        if self.settings.extra_final_merges or self.ranpac is not None:
            self.merge_comparison = self._compare_merges(scenario)
            results.append({"phase": "merge_comparison", "results": self.merge_comparison})
        print("\n" + "=" * 60 + "\nEXPERIMENT COMPLETED\n" + "=" * 60)
        return results

    def _compare_merges(self, scenario):
        """Score the extra final merges and the RanPAC head on the same groups."""
        main_type, main_model = self.settings.final_merge_type, self.merged_model
        merges = [main_type] + [m for m in self.settings.extra_final_merges if m != main_type]
        comparison = {}
        for merge_type in merges:
            if merge_type == main_type:
                model = main_model
                comparison[merge_type] = [float(a) for a in self.merged_accuracies]
            else:
                print(f"\nExtra final merge: {merge_type}")
                model = self._merge_groups(merge_type)
                comparison[merge_type] = self._accuracies(model, scenario, head="linear")
            if self.ranpac is not None:
                comparison[f"{merge_type} + RanPAC head"] = self._accuracies(model, scenario, head="ranpac")
            if model is not main_model:
                del model

        print("\nFINAL MERGE COMPARISON (average accuracy over all tasks)")
        for name, accuracies in comparison.items():
            print(f"  {name:32s} {np.mean(accuracies):6.2f}%")
        if self.ranpac is not None:
            print(f"  RanPAC ridge (chosen on all tasks' held-out statistics): {self.ranpac.ridge:g}")
        return comparison

    # -- reporting ----------------------------------------------------------------------------

    def print_evaluation_grid(self, current_task):
        headers = [f"Task {i}" for i in range(current_task + 1)]
        rows, averages = [], []
        for trained_on in range(current_task + 1):
            accs = [self.accuracy_matrix[trained_on][e] for e in range(trained_on + 1)]
            rows.append([f"Task {trained_on}"] + [f"{a:.2f}" for a in accs] + ["-"] * (current_task - trained_on))
            averages.append(np.mean(accs))
        print("\nEvaluation Results Grid:")
        print(tabulate(rows, headers=["Trained On \\ Eval On"] + headers, tablefmt="grid"))
        print(f"\nAverage accuracy: {np.mean(averages):.2f}%")

        print("\nCurrent Group Assignments:")
        for g_id, group in enumerate(self.groups):
            print(f"Group {g_id} (α={group['alpha_param'].data.item():.2f}, size={group['size']}): Tasks {group['tasks']}")
        stats = self.performance_monitor.get_all_stats().get("training")
        if stats:
            print("\nTraining Performance (so far):")
            print(f"  • Total training time: {stats['total_time']:.2f}s")
            print(f"  • Avg monitored phase: {stats['avg_time']:.2f}s")
            print(f"  • Max GPU memory: {stats['peak_gpu_memory_gb']:.2f} GB")

    def calculate_forgetting(self):
        """Accuracy right after learning each task minus accuracy after the last task."""
        per_task = {}
        for task_id in range(self.num_tasks - 1):
            initial = float(self.accuracy_matrix[task_id, task_id])
            final = float(self.accuracy_matrix[self.num_tasks - 1, task_id])
            per_task[task_id] = {"initial_acc": initial, "final_acc": final, "forgetting": initial - final}
        average = sum(t["forgetting"] for t in per_task.values()) / max(1, self.num_tasks - 1)
        print(f"Average forgetting: {average:.2f}%")
        return {"per_task": per_task, "average": float(average)}

    # -- parameter accounting (Tables 4 and 7) --------------------------------------------------

    def _count_parameters_before_merge(self):
        base = count_parameters(self.base_model)
        classifier = count_parameters(self.classifier)
        adapters = nonzero = 0
        for group in self.groups:
            if group.get("adapter") is not None:
                t, nz = param_counts(group["adapter"])
                adapters += t
                nonzero += nz
        alphas = sum(g["alpha_param"].numel() for g in self.groups if g.get("alpha_param") is not None)
        return {"base_params": base, "classifier_params": classifier, "group_adapter_params": adapters,
                "group_adapter_nonzero_params": nonzero, "alpha_params": alphas,
                "total_params": base + classifier + adapters + alphas}

    def _count_parameters_after_merge(self):
        classifier = count_parameters(self.classifier)
        merged, nonzero = param_counts(self.merged_model) if self.merged_model is not None else (0, 0)
        return {"merged_params": merged, "merged_nonzero_params": nonzero, "classifier_params": classifier,
                "total_params": merged + classifier}

    # -- RanPAC head (optional, not part of HAM) ----------------------------------------------

    @torch.no_grad()
    def _ranpac_update(self, data_loader):
        """Add this task's features to the RanPAC statistics, from the merged-so-far model (or the
        pre-merge model).

        The loader applies the training augmentations, so this runs on its own random state,
        seeded by the run's seed and the task index: training is unchanged and the statistics are
        reproducible.
        """
        with torch.random.fork_rng(devices=self._cuda_devices()):
            torch.manual_seed(1_000_003 * self.seed + self.ranpac.num_updates)
            if self.settings.ranpac_features == "merged":
                print("RanPAC: merging the current groups to extract this task's features")
                feats, labels = self._collect_features(data_loader, merged=True)
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()   # the merged model was freed on return
            else:
                feats, labels = self._collect_features(data_loader, merged=False)
        self.ranpac.update(feats, labels)
        print(f"RanPAC: {len(labels)} samples added")

    def _collect_features(self, data_loader, merged):
        """Features and labels of a loader, under the merged-so-far model or the pre-merge model."""
        if merged:
            model = self._merge_groups(self.settings.final_merge_type)
            model.eval()
        feats, labels = [], []
        for inputs, targets, _ in data_loader:
            inputs = inputs.to(self.device)
            f = self._features(model, inputs) if merged else self.forward_eval(inputs)
            feats.append(f.float().cpu())
            labels.append(targets.cpu())
        return torch.cat(feats), torch.cat(labels)

    def _cuda_devices(self):
        return [self.device] if self.device.type == "cuda" else []
