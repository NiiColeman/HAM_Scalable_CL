# HAM: Hierarchical Adapter Merging for Scalable Continual Learning

**Eric Nuertey Coleman**\*, Luigi Quarantiello\*, Samrat Mukherjee, Julio Hurtado, Vincenzo Lomonaco
\* equal contribution · University of Pisa · IIT Bombay · University of Warwick · LUISS University

[arXiv:2509.13211](https://arxiv.org/abs/2509.13211v3) ·
[PDF](paper/HAM_arXiv_2509.13211v3.pdf) ·
[Code](src/ham/)

## Summary

Continual learning with large pre-trained models usually keeps one LoRA adapter per task.
That stops scaling on long task sequences: memory and compute grow with every task, and
merging many adapters at the end causes interference. HAM organizes adapters into groups
while it learns. For each new task it trains a LoRA adapter together with a learnable importance
scalar, prunes it, and assigns it by similarity to one of a fixed number of balanced groups.
The grouping is not a permanent merge: every task keeps its own adapter, and when a closer
adapter arrives for a full group, the group's least similar member moves to another group. After training, each group's adapters are concatenated and the groups are merged
into a single adapter, so the deployed model costs the same as one LoRA model regardless of how
many tasks it has seen.

On 50-task class-incremental benchmarks HAM had the best accuracy averaged over CIFAR-100,
CUB-200 and Tiny-ImageNet, with its largest gain on fine-grained CUB-200. It roughly halved
forgetting compared with SD-LoRA and was about twice as fast as SD-LoRA in training and inference.

## Method

| Phase 1: task-specific training | Phase 2: grouping, pruning, concatenation |
|---|---|
| ![Phase 1](figures/ham_phase1_task_training.png) | ![Phase 2](figures/ham_phase2_grouping.png) |

1. **Task-specific training.** A new adapter ΔW_i and its scalar α_i are trained on task T_i.
   The backbone and the existing group adapters stay frozen, but the group scalars α_G are
   updated so the relative weight of old and new knowledge stays balanced.
2. **Group association.** The number of groups G_max is a hyperparameter, and each group holds
   at most ⌈T / G_max⌉ tasks so that groups stay balanced. The new adapter goes to the group with
   the highest |cosine similarity| on the last LoRA layer. If no group passes the similarity
   threshold and fewer than G_max groups exist, a new group opens. If the closest group is full
   and the new adapter is closer to it than the group's least similar member, the new adapter
   takes that place and the displaced one moves to its closest other group.
3. **Pruning.** Each task adapter keeps its top-k% weights by magnitude and is stored with its
   scalar. A group acts through its current members and is rebuilt whenever they change.
   The group scalar is the mean of its members' scalars.
4. **After training.** Each group's pruned adapters are concatenated. Balanced groups have
   equal rank, so they can be merged with linear, TIES or DARE-TIES merging, using the learned
   group factors, normalised to sum to 1, as the merge weights. The result is one adapter with
   the rank of a single group, and W_final = W_0 + ΔW_merged.

Settings: ViT-B/16, LoRA rank 16, keep 60% of weights, G_max = 2 groups of at most ⌈T / 2⌉
tasks, similarity threshold 0.03, learning rate 1e-3, batch size 64. Epochs per task: 5 on
CIFAR-100, 15 on CUB-200, 20 on ImageNet-R, the same for every baseline.

## Key results

Average accuracy (%) after **50 tasks** (paper, Table 1):

| Method | CIFAR-100 | CUB-200 | Tiny-ImageNet |
|---|---|---|---|
| Linear merging | 64.29 | 45.04 | 80.13 |
| DualPrompt | 61.25 | 49.44 | 74.83 |
| SEMA | 65.86 | 32.02 | **83.56** |
| InfLoRA | 49.10 | 36.02 | 65.70 |
| SD-LoRA | 71.63 | 47.56 | 79.48 |
| **HAM** | **71.78** | **55.17** | 83.29 |

Average forgetting across the three datasets (paper, Table 2):

| Method | Forgetting (%) |
|---|---|
| SEMA | 12.93 |
| SD-LoRA | 18.67 |
| InfLoRA | 29.66 |
| **HAM** | **9.75** |

Additional results on ImageNet-R:

| Tasks | HAM | InfLoRA | SD-LoRA |
|---|---|---|---|
| 10 | 73.45 | 75.52 | 77.37 |
| 100 | **49.44** | 29.94 | 47.73, stopped after 64 tasks (GPU memory) |

| ImageNet-R, 10 tasks | Total training time (s) | Speed-up |
|---|---|---|
| SD-LoRA | 5297 | 1.0x |
| InfLoRA | 3588 | 1.4x |
| **HAM** | **3389** | **1.6x** |

![Accuracy as the number of tasks grows, CUB-200](figures/accuracy_vs_tasks_cub200.png)

## Running the code

The original HAM code was lost. [`src/ham/`](src/ham/) is a reconstruction from the paper;
[RECOVERY.md](RECOVERY.md) lists exactly what was rebuilt and what was assumed.

```bash
pip install -r requirements.txt && pip install -e .     # environment used: .venv (Python 3.11)
python tests/test_ham.py                                 # 26 checks on CPU, no data needed
python main.py --config configs/smoke_cifar100_cpu.yaml --device cpu
python main.py --config configs/ham_cifar100_50.yaml --device 0 --gpu_memory_limit_gb 9
GPU=1 MEM_GB=9 scripts/run_queue.sh scripts/queue.txt   # the full batch: vision seeds 0-2, language models
python scripts/summarize.py                              # tables of every finished run
```

| Path | What it holds |
|---|---|
| `src/ham/core.py` | HAM on plain tensors, independent of any framework: pruning (Eq. 5), similarity (Eq. 3), balanced groups with displacement and group factors (Eq. 4), concatenation (Eq. 6), final merges (Sec. 3.3) |
| `src/ham/methods/` | `ham.py`, the vision method: task training, grouping, final merge and evaluation on PEFT ViT adapters; `frozen_ranpac.py`, the frozen-backbone control |
| `src/ham/models/` | ViT backbones, the optional RanPAC head (not part of HAM), and HAM's LoRA layers for language models |
| `src/ham/utils/` | Configs, datasets and continual-learning benchmarks, results, performance monitoring |
| `configs/`, `scripts/`, `tests/` | One config per dataset and task count, run scripts, tests |
| `third_party/` | Patches to O-LoRA and TreeLoRA for the language-model experiments ([docs/llm.md](docs/llm.md)) |

Because merging happens after training, one run can compare several final merges: the configs
merge with TIES and also evaluate linear and DARE-TIES, and the results folder gets a
`merge_comparison.json`. Nine more merges are available: DARE-linear, magnitude pruning, five
SVD-based variants, MagMax, and exact concatenation. Setting `ranpac_head: true` also scores the
merged model with a RanPAC head (McDonnell et al., 2023), fitted from per-task statistics, with
its ridge chosen on held-out statistics of all tasks seen so far. `--method frozen_ranpac` runs the
control for any config: the frozen pretrained backbone with the same head and no adapters.
`--gpu_memory_limit_gb` caps the run's GPU memory on a shared GPU. The datasets live in
`/scratch/eric/data`; results go to `results/`.

## Folder contents

| Path | What it is |
|---|---|
| `paper/HAM_arXiv_2509.13211v3.pdf` | Public arXiv version |
| `paper/arxiv_v3_source/` | Full LaTeX source and original figures, from arXiv |
| `figures/` | Method diagrams and result plots as PNGs |
| `src/ham/`, `configs/`, `scripts/`, `tests/`, `main.py` | Reconstructed implementation, configs, run scripts and tests |
| `third_party/`, `docs/llm.md` | Language-model experiments (O-LoRA / T5-large and TreeLoRA / Qwen2.5-1.5B) |
| `RECOVERY.md` | Provenance of every recovered piece and reconstruction notes |
