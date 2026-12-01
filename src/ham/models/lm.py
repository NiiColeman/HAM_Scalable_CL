"""HAM for language models: LoRA layers that apply Eq. 2 per layer, and evaluation models.

    h = W0 x + sum_j alpha_Gj * B_Gj A_Gj x + alpha_t * s * B_t A_t x

The group adapters (concatenations of pruned task adapters, from HAMCore) are frozen buffers
rebuilt between tasks; the current task's A_t, B_t and the factors alpha_t, alpha_Gj are trained.
The factors are shared by every layer and live in one HAMController. The vision code adds the
same terms to the backbone's output features (the original code's choice); here the paper's per-layer form is
used, which needs a single forward pass.

An evaluation model is the base model plus frozen adapters: the groups weighted by their factors
(what HAM scores after each task) or one merged adapter (after the final merge). It is saved as
ham_state.pt next to whatever the training framework saves for a round.
"""

from __future__ import annotations

import math
import os
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn

from ..core import Tensors

STATE_FILE = "ham_state.pt"


# ======================================================================================
# Layers
# ======================================================================================

class HAMController(nn.Module):
    """Trainable importance factors: alpha_t for the current task and alpha_G for each group."""

    def __init__(self, max_groups: int):
        super().__init__()
        self.alpha_task = nn.Parameter(torch.ones(1))
        self.alpha_groups = nn.Parameter(torch.ones(max_groups))

    def reset_task(self):
        with torch.no_grad():
            self.alpha_task.fill_(1.0)   # a new task's factor starts at 1, as in the vision code

    def set_groups(self, alphas: Sequence[float]):
        with torch.no_grad():
            self.alpha_groups.fill_(1.0)
            for i, a in enumerate(alphas):
                self.alpha_groups[i] = float(a)


class HAMLinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, lora_alpha: float, dropout: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.scaling = float(lora_alpha) / self.r
        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r, dtype=torch.float32))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.num_groups = 0
        self.use_task = True
        object.__setattr__(self, "_controller", None)   # shared, registered once on the model
        self.reset_task()

    @property
    def weight(self):   # lets code that reads `module.weight` (e.g. dtype checks) keep working
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def reset_task(self):
        """Fresh current adapter: A Kaiming-uniform, B zero (PEFT's LoRA initialisation)."""
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.lora_B.zero_()

    def set_groups(self, groups: Sequence[Tuple[torch.Tensor, torch.Tensor]]):
        """Install frozen group adapters (A, B) with any scaling already folded into B."""
        for i in range(self.num_groups):
            delattr(self, f"group_A_{i}")
            delattr(self, f"group_B_{i}")
        device, dtype = self.lora_A.device, self.lora_A.dtype
        for i, (A, B) in enumerate(groups):
            self.register_buffer(f"group_A_{i}", A.to(device=device, dtype=dtype).contiguous())
            self.register_buffer(f"group_B_{i}", B.to(device=device, dtype=dtype).contiguous())
        self.num_groups = len(groups)

    def task_tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.lora_A.detach(), (self.lora_B.detach() * self.scaling)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        ctrl = self._controller
        if self.num_groups == 0 and not self.use_task:
            return out
        # The adapter terms are computed in the adapter's dtype (float32, or bf16 when DeepSpeed's
        # bf16 mode has cast the whole model), as PEFT does.
        dtype = self.lora_A.dtype
        xf = x.to(dtype)
        extra = None
        for i in range(self.num_groups):
            A = getattr(self, f"group_A_{i}").to(dtype)
            B = getattr(self, f"group_B_{i}").to(dtype)
            term = ctrl.alpha_groups[i] * ((xf @ A.t()) @ B.t())
            extra = term if extra is None else extra + term
        if self.use_task:
            term = (ctrl.alpha_task * self.scaling) * ((self.lora_dropout(xf) @ self.lora_A.t()) @ self.lora_B.t())
            extra = term if extra is None else extra + term
        return out + extra.to(out.dtype)


def _get_parent(model: nn.Module, name: str):
    parent = model
    parts = name.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def inject(model: nn.Module, target_modules: Iterable[str], r: int, lora_alpha: float, dropout: float,
           max_groups: int) -> Tuple[Dict[str, HAMLinear], HAMController]:
    """Replace every nn.Linear whose last name component is in target_modules by a HAMLinear.

    Freezes the rest of the model. Returns {layer name: HAMLinear} in model order and the
    controller, which is registered on the model as `ham_controller` (so the model must not be an
    nn.Sequential, which would call it).
    """
    targets = set(target_modules)
    for p in model.parameters():
        p.requires_grad = False
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.split(".")[-1] in targets]
    if not names:
        raise ValueError(f"No nn.Linear named {sorted(targets)} found.")
    controller = HAMController(max_groups)
    model.add_module("ham_controller", controller)
    layers = {}
    for name in names:
        parent, attr = _get_parent(model, name)
        base = getattr(parent, attr)
        layer = HAMLinear(base, r, lora_alpha, dropout).to(base.weight.device)
        object.__setattr__(layer, "_controller", controller)
        setattr(parent, attr, layer)
        layers[name] = layer
    controller.to(next(iter(layers.values())).lora_A.device)
    return layers, controller


def trainable_parameters(layers: Dict[str, HAMLinear], controller: HAMController, train_group_alphas: bool = True):
    params = [p for layer in layers.values() for p in (layer.lora_A, layer.lora_B)]
    params.append(controller.alpha_task)
    if train_group_alphas:
        params.append(controller.alpha_groups)
    return params


def current_task_tensors(layers: Dict[str, HAMLinear]) -> Tensors:
    return {name: layer.task_tensors() for name, layer in layers.items()}


def install_groups(layers: Dict[str, HAMLinear], controller: HAMController, group_tensors: List[Tensors],
                   alphas: Sequence[float]):
    """Put the given group adapters (one {layer: (A, B)} per group) and factors into the model."""
    for name, layer in layers.items():
        layer.set_groups([g[name] for g in group_tensors])
    controller.set_groups(alphas)


def set_mode(layers: Dict[str, HAMLinear], use_task: bool):
    for layer in layers.values():
        layer.use_task = use_task


# ======================================================================================
# Evaluation models
# ======================================================================================

def save_eval_model(path: str, layer_config: dict, adapters: List[Tensors], alphas: Sequence[float], kind: str,
                    extra: dict = None):
    """layer_config: target_modules, r, lora_alpha, dropout, max_groups (to rebuild the layers)."""
    os.makedirs(path, exist_ok=True)
    torch.save(
        {
            "kind": kind,                          # "groups" or "merged:<type>"
            "layer_config": dict(layer_config),
            "adapters": [{n: (A.cpu(), B.cpu()) for n, (A, B) in a.items()} for a in adapters],
            "alphas": [float(a) for a in alphas],
            "extra": extra or {},
        },
        os.path.join(path, STATE_FILE),
    )


def load_for_inference(model: nn.Module, path: str, log=print) -> nn.Module:
    """Inject HAM layers into a freshly loaded base model and install the saved adapters."""
    state = torch.load(os.path.join(path, STATE_FILE), map_location="cpu")
    cfg = state["layer_config"]
    max_groups = max(int(cfg["max_groups"]), len(state["adapters"]))
    layers, controller = inject(model, cfg["target_modules"], r=cfg["r"], lora_alpha=cfg["lora_alpha"],
                                dropout=cfg["dropout"], max_groups=max_groups)
    missing = set(layers) ^ set(state["adapters"][0]) if state["adapters"] else set()
    if missing:
        raise ValueError(f"Saved adapters and model layers differ: {sorted(missing)[:5]} ...")
    install_groups(layers, controller, state["adapters"], state["alphas"])
    set_mode(layers, use_task=False)
    for p in model.parameters():
        p.requires_grad = False
    log(f"HAM: loaded {state['kind']} from {path} ({len(state['adapters'])} adapter(s), "
        f"factors {[round(a, 4) for a in state['alphas']]}, ranks "
        f"{[next(iter(a.values()))[0].shape[0] for a in state['adapters']]})")
    return model
