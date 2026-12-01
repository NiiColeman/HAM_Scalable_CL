# HAM recovery notes

Written 2026-11-23. The original HAM code, experiment logs and local paper files were lost
together with their backup. This file records what was recovered, from where, what was
rebuilt, and every assumption made while rebuilding.

## Recovered material

| Item | Source | Status |
|---|---|---|
| arXiv PDF, LaTeX source, original figures | arXiv:2509.13211 v3, downloaded from arXiv | `paper/` |
| Author list and affiliations | arXiv metadata and the LaTeX source | In README |
| Implementation | Rebuilt, see below | `src/ham/` |

## How the code was rebuilt

The training loop, evaluation and data utilities are adapted from the public code of GLAM
([atlas-luiss/GLAM](https://github.com/atlas-luiss/GLAM), commit `27ad511`), which was built on the
original HAM code; the credit is in `src/ham/methods/ham.py`. On that loop, `methods/ham.py`
implements HAM as the paper describes it, and `core.py` holds HAM's logic on plain tensors, which
the language-model experiments also use:

| Step | Implementation |
|---|---|
| Task training (Eq. 2) | A new LoRA adapter and factor per task, next to the frozen group adapters weighted by their trainable factors |
| Similarity (Eq. 3) | abs. cosine of vec(B·A), last LoRA layer |
| Pruning (Eq. 5) | Every task adapter, top-k% by magnitude; each task's pruned adapter is kept |
| Group membership | An assignment during training: G_max groups, each capped at ⌈T / G_max⌉ tasks; a closer newcomer to a full group displaces its least similar member, which moves to its closest other group |
| Within a group (Eq. 6) | Concatenation of the members' pruned adapters, rebuilt when membership changes and done for good after training |
| Group factor (Eq. 4) | Running mean of member factors |
| Final merge (Sec. 3.3) | Linear, TIES or DARE-TIES of the groups, with the learned factors normalised to sum to 1 as merge weights; nine more merges available |

Other additions: Tiny-ImageNet loading, class and sample limits for quick tests, more final
merges, and adapter parameter counts for Tables 4 and 7 that include the frozen group adapters. Also not part of HAM: an optional RanPAC head, ported from the
lab toolkit, and a GPU memory cap for shared GPUs. The RanPAC head is fitted after each task from
that task's features under the merged-so-far model; the linear head still trains the adapters.
Early tasks' statistics therefore come from older versions of the model.

Since 2026-12-01 the head chooses its ridge strength differently from RanPAC. RanPAC picks it after
each task from that task's samples alone (fit on 80%, score on 20%). On small tasks (60-120 images:
CUB-200 with 50 or 100 tasks, ImageNet-A with 100) the choice jumped between 1e-8 and 1e6, and
when the last task picked 1e-8 the final solve was near-singular: one seed in each of those
settings scored at chance. Now each task's samples are split 80/20 into fitting and validation
statistics summed over all tasks seen so far; the ridge with the lowest validation error of the
fit on all fitting statistics is chosen once, when the head is first used, and the head is solved
on all statistics. Only sums over samples are kept, as in RanPAC. The control
`--method frozen_ranpac` (frozen pretrained backbone, same head, no adapters) measures what the
head gives on its own. Results with the per-task rule are in `results/archive/seeds_ridge_per_task/`.

Since 2026-11-24, each final merge runs on its own random state seeded by the run's seed, and so
does the RanPAC head's feature collection (seeded by run seed and task index), because its loader
applies the training augmentations. Before, both drew from the global random state, which other
code advanced as a side effect (building PEFT models initialises LoRA layers). DARE's masks and
the RanPAC statistics are now reproducible on their own; training and every other result are
unchanged (checked bit for bit, see below).

## Choices where the paper is silent or inconsistent

1. **Similarity threshold τ_sim.** Not reported in the paper. Confirmed by Eric on 2026-11-23:
   0.03. With G_max = 2 it only decides when the second group opens.
2. **Epochs per task.** Not reported in the paper. Confirmed by Eric on 2026-11-23 for HAM and
   all baselines: 5 on CIFAR-100, 15 on CUB-200, 20 on ImageNet-R and ImageNet-A.
   For Tiny-ImageNet Eric recalls 5 or 10; the config uses 10. A later timing table lists 15
   epochs for ImageNet-R, which conflicts with 20; the configs use 20.
3. **Optimizer.** The paper says AdamW. The code uses Adam with zero weight decay, which is identical.
4. **Where α is applied.** Confirmed by Eric on 2026-11-23: the learned factor is normalised
   and used as the merge weight. The code divides the group factors by their sum. The paper's
   text instead scales each group by α and merges with equal weights; that is available as
   `merge_weighting: paper_text`. During training each group acts through its members' combined
   adapter scaled by its trainable α_G, as in Eq. 2. Not yet confirmed: whether the model instead
   used every earlier task's own adapter and α_t during training, as Algorithm 1 suggests.
5. **Final merge algorithm.** Confirmed by Eric on 2026-11-23: linear, TIES and DARE-TIES, the
   three in Table 6. These are PEFT's same-rank merges, which is why unequal groups needed
   zero-padding, and they give an adapter with the rank of one group, as the paper states
   (r_merged = m·r). They combine the A and B matrices separately, so they are close to, but not
   exactly, Eq. 7. TIES and DARE used density 0.5, confirmed by Eric on 2026-11-23.
   Added for comparison: DARE-linear and magnitude pruning; SVD variants of task arithmetic,
   TIES, DARE-TIES, DARE-linear and magnitude pruning, which merge the full weight updates and
   compress back to the group rank; MagMax (Marczak et al., 2024), which keeps the
   largest-magnitude value per weight; and exact concatenation, which is Eq. 7 literally. List any
   of them under `extra_final_merges` to evaluate them after the same training run.
6. **Grouping.** Described by Eric on 2026-11-23. During training, groups are assignments, not
   permanent merges; concatenation and the final merge happen after training. The number of
   groups is a hyperparameter, and a maximum group size keeps groups balanced, because merging
   groups of unequal size needed zero-padding, which caused problems. When a new adapter is closer
   to a group than an existing member, that member moves to its closest other group. Table 4 of
   the paper fits this: two groups of exactly 5 tasks out of 10, with task 0 ending in group 1.
   Details chosen here, to confirm: the size cap defaults to ⌈T / G_max⌉; a member's closeness to
   its group is measured against the other members only; a displaced adapter cannot return to the
   group it just left; a new group opens only while fewer than G_max groups exist and no group
   passes τ_sim; the group factor is updated as a running mean when members join or swap. The
   paper's main-text rule, with no size cap and no moves, is available as `grouping: main_text`.
7. **Pruning the first adapter of a group.** Not stated, but Table 4 (5.90M to 3.54M weights for
   10 adapters at k = 0.6) only adds up if every adapter is pruned. Implemented that way.
8. **Scale of the merged model.** During training and evaluation, each group's contribution is
   added with its factor α_G (Eq. 2). The final merge uses weights that sum to 1. With two groups
   the merged model therefore applies roughly half the update the pre-merge model does. This
   follows the paper and Eric's description; worth checking against the original numbers.
9. **Inherited details.** LoRA on the fused qkv projections only, dropout 0.1, LoRA scaling 1.
   The paper's adapter size confirms qkv-only: 12 blocks × (16·768 + 2304·16) = 0.59M per adapter.
   The classifier is one linear head trained on the current task's classes only. Group adapters are
   combined in feature space during training, as in the original code.
10. **Normalization.** CIFAR-100 and Tiny-ImageNet use mean and std 0.5, matching the timm
    ViT-B/16 weights. CUB-200 uses ImageNet statistics, as in the original data code.

## Verification done

`tests/test_ham.py` has 26 checks, run on CPU with an untrained ViT-Tiny:

- Vision method: concatenation equals the weighted sum of updates; similarity is the absolute
  cosine of B·A across ranks; pruning keeps 60% of weights by the original code's rule; groups
  respect the size cap and end balanced; a closer newcomer displaces a full group's least similar
  member; every group adapter equals the concatenation of its members and its factor their mean;
  the main-text rule neither caps nor moves; merge weights are the normalised factors; the PEFT
  linear merge matches its formula with and without padding and under both weightings; the exact,
  SVD and MagMax merges match independent calculations; all twelve merges run; merges are seeded
  and leave the global random state alone; parameter counts.
- `core.py`'s tensor merges, used for language models, equal the vision code's PEFT merges
  (linear, TIES, magnitude pruning, exact, MagMax, DARE at density 1; both weightings; unequal
  groups), and `HAMCore` survives saving and loading.
- The RanPAC head's ridge regression and its ridge selection over all tasks' held-out statistics.
- The language-model layers compute Eq. 2 per layer, train only the current adapter and the
  factors, and reload identically.

Refactoring check (2026-11-24): two CPU runs of `main.py` (ViT-Tiny, CIFAR-100 subsets, 4 and 6
tasks, the second with a displacement, every final merge, RanPAC head) gave bit-identical accuracy
matrices, groups, forgetting and linear-head merge scores before and after the code was
reorganised into `src/ham/`, and identical results on repeated runs. Only the RanPAC-head scores
changed, from the seeding described above. The same two runs were bit-identical in every result
file (accuracy matrices, groups, forgetting, all merge scores with both heads) before and after
the training loop was folded into `methods/ham.py` on 2026-12-01.

## Not recovered or not yet done

- The original code, logs, checkpoints and raw results.
- Full-scale runs reproducing Tables 1 to 7. The paper's numbers have not been re-obtained with
  this code.
- Baselines. The paper used official SD-LoRA, InfLoRA and SEMA code, `mammoth` for the prompt
  methods, and `peft` for the merging baselines. Your GitHub forks `mammoth` and `mammothbaselines`
  may hold the baseline setup.

## Environment notes

- `.venv`: Python 3.11, torch 2.7.0 with CUDA 12.8, which supports the RTX PRO 6000
  Blackwell GPUs, plus the pinned packages in `requirements.txt`.
- The root disk holding the home folder is nearly full. Keep caches and downloads on /scratch,
  for example by setting `UV_CACHE_DIR` and `HF_HOME` to folders there.
