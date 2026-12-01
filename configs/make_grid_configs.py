"""Write configs/ham_<dataset>_<tasks>.yaml: one config per dataset and task count, one protocol.

    python configs/make_grid_configs.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = {
    # name: (config name, data path, epochs, epochs note, task counts, where the task counts come from)
    "cifar100": ("cifar100", "/scratch/eric/data/cifar100", 5, "confirmed by Eric (HAM and all baselines)",
                 (10, 20, 50), "paper Table 1 (50), Fig. 3b (10, 20, 50), Tables 5-6 (10, 20)"),
    "cub200": ("cub200", "/scratch/eric/data/cub200/CUB_200_2011", 15, "confirmed by Eric (HAM and all baselines)",
               (10, 20, 50, 100), "paper Table 1 (50) and Fig. 3a (10, 20, 50, 100)"),
    "tinyimagenet": ("tiny-imagenet", "/scratch/eric/data/tiny-imagenet/tiny-imagenet-200", 10,
                     "Eric recalls 5 or 10; 10 used here", (50,), "paper Table 1 (50)"),
    "imagenet_r": ("imagenet-r", "/scratch/eric/data/imagenet-r", 20, "confirmed by Eric (HAM and all baselines)",
                   (10, 20, 100), "additional ImageNet-R results (10, 20, 100)"),
    "imagenet_a": ("imagenet-a", "/scratch/eric/data/imagenet-a", 20, "confirmed by Eric (HAM and all baselines)",
                   (10, 20, 100), "not in the paper; same task counts as ImageNet-R"),
}
TEMPLATE = """# HAM on {pretty} with {T} tasks. Task counts for this dataset: {source}.
# Multi-seed protocol (one per dataset and task count, seeds 0-2; the seed sets the class order{split}).
# TIES is the main merge, so the RanPAC head's statistics come from TIES-merged models;
# linear and DARE-TIES are also evaluated after the same training run, with both heads.
# HAM settings: ViT-B/16, LoRA rank 16, keep the top 60% of weights per adapter,
# G_max = 2 groups, lr 1e-3, batch 64. See ../RECOVERY.md for values the paper does not state.
seed: 0

dataset:
  name: "{name}"
  data_path: "{path}"
  num_tasks: {T}

backbone: "vit_base_patch16_224"

training:
  epochs: {epochs}{pad}# {epochs_note}
  batch_size: 64
  lr: 0.001
  weight_decay: 0.0       # the paper says AdamW; with zero weight decay Adam is identical

active_method:
  name: "ham"
  rank: 16
  num_groups: 2           # G_max
  top_k_ratio: 0.6        # k: fraction of weights kept by magnitude pruning
  similarity_threshold: 0.03   # tau_sim (confirmed by Eric)
  orthogonality_grouping: false   # true reproduces the Table 3 ablation
  similarity_layers: "last"       # Eq. 3 uses the last LoRA layer
  grouping: "balanced"            # capacity-limited groups with displacement (original code);
                                  # "main_text" = Sec. 3.2.2 as written
  max_group_size: null            # default ceil(num_tasks / num_groups), keeps group ranks equal
  final_merge_type: "ties"        # linear, ties, dare_ties (the three in Table 6), dare_linear,
                                  # magnitude_prune, svd, ties_svd, dare_ties_svd, dare_linear_svd,
                                  # magnitude_prune_svd, magmax, exact
  merge_weighting: "normalized_alpha"   # learned group factors normalised to sum to 1 (original code)
  extra_final_merges: ["linear", "dare_ties"]   # evaluated after the same training run
  final_merge_density: 0.5        # TIES / DARE (confirmed by Eric); a number or {{merge: density}}
  ranpac_head: true               # true: also score the merged model with a RanPAC head
  ranpac_proj_dim: 10000
  ranpac_features: "merged"       # statistics from the merged-so-far model, or "pre_merge"
"""
PRETTY = {"cifar100": "CIFAR-100", "cub200": "CUB-200", "tinyimagenet": "Tiny-ImageNet",
          "imagenet_r": "ImageNet-R", "imagenet_a": "ImageNet-A"}
for key, (name, path, epochs, note, counts, source) in DATASETS.items():
    for T in counts:
        split = "; for ImageNet-R/A it also sets the 70/30 train/test split" if key.startswith("imagenet") else ""
        text = TEMPLATE.format(pretty=PRETTY[key], T=T, source=source, split=split, name=name, path=path,
                               epochs=epochs, pad=" " * (16 - len(str(epochs))), epochs_note=note)
        with open(os.path.join(HERE, f"ham_{key}_{T}.yaml"), "w") as f:
            f.write(text)
        print(f"configs/ham_{key}_{T}.yaml")
