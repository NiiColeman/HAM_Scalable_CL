"""Control: the pretrained backbone, frozen, with HAM's RanPAC head and no adapters.

It measures how much of HAM + RanPAC the head gives on its own. Features are collected the way
HAM collects them for its head (each task's training set with the training augmentations, in
order, on a random state seeded by the run's seed and the task index), so the two runs differ only
in the backbone: pretrained here, HAM's merged-so-far model there.

    python main.py --config configs/ham_cifar100_10.yaml --method frozen_ranpac
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..models.ranpac import RanPACHead
from ..utils.config import resolve_device

NAME = "frozen backbone + RanPAC head"


class FrozenRanPAC:
    def __init__(self, base_model, config):
        self.config = config
        self.device = resolve_device(config.get("device"))
        self.model = base_model.to(self.device).eval()
        self.seed = int(config.get("seed", 0))
        self.batch_size = config["training"]["batch_size"]
        method = config["active_method"]
        self.head = RanPACHead(num_classes=config["num_classes"],
                               proj_dim=int(method.get("ranpac_proj_dim", 10000)),
                               seed=self.seed, stats_device=method.get("ranpac_device", "cpu"))
        self.accuracy_matrix = []
        self.merge_comparison = None

    @torch.no_grad()
    def _features(self, loader):
        feats, labels = [], []
        for inputs, targets, _ in loader:
            with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                feats.append(self.model(inputs.to(self.device)).float().cpu())
            labels.append(targets.cpu())
        return torch.cat(feats), torch.cat(labels)

    def run_experiment(self, scenario):
        cuda = [self.device] if self.device.type == "cuda" else []
        for task_id, experience in enumerate(scenario.train_stream):
            loader = DataLoader(experience.dataset, batch_size=self.batch_size, shuffle=False)
            with torch.random.fork_rng(devices=cuda):
                torch.manual_seed(1_000_003 * self.seed + task_id)
                feats, labels = self._features(loader)
            self.head.update(feats, labels)
            print(f"Task {task_id}: {len(labels)} samples added to the RanPAC statistics")

        accuracies = []
        for task_id, experience in enumerate(scenario.test_stream):
            feats, labels = self._features(DataLoader(experience.dataset, batch_size=self.batch_size))
            accuracies.append(100.0 * (self.head.logits(feats).argmax(dim=1) == labels).float().mean().item())
        print(f"RanPAC ridge (chosen on all tasks' held-out statistics): {self.head.ridge:g}")
        print(f"{NAME}: average accuracy {np.mean(accuracies):.2f}%")
        self.accuracy_matrix = [accuracies]
        self.merge_comparison = {NAME: accuracies}
        return accuracies
