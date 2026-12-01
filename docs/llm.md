# HAM on language models

Language-model experiments for HAM: continual learning of text-classification tasks with a large
language model, compared with O-LoRA, IncLoRA, sequential LoRA and TreeLoRA.

Two setups run HAM inside the baselines' own code, so data, prompts, training settings and
scoring are shared with the methods it is compared with:

| Setup | Code | Model | Methods run here |
|---|---|---|---|
| A | [O-LoRA](https://github.com/cmnfriend/O-LoRA) `07117e1` (MIT) | T5-large | HAM, O-LoRA, IncLoRA |
| B | [TreeLoRA](https://github.com/ZinYY/TreeLoRA) `1c7260c` (no license) | Qwen2.5-1.5B-Instruct | HAM, SeqLoRA, TreeLoRA, others in TreeLoRA's code |

Both use O-LoRA's task sequences: the standard benchmark (orders 1-3, four tasks: DBpedia,
Amazon, Yahoo, AG News) and the long sequence (orders 4-6, fifteen tasks from GLUE, SuperGLUE,
IMDB and the standard datasets). Setup A uses O-LoRA's full data (up to 14,000 training and
7,600 test examples per task); setup B uses TreeLoRA's 500 / 100 per-task subsets.

## HAM for language models

HAM's logic is `src/ham/core.py`, the same code the vision experiments use (pruning, similarity on
the last block, balanced groups with displacement, group factors, concatenation, final merges).
`src/ham/models/lm.py` adds what is specific to language models:

- `HAMLinear` applies Eq. 2 in each adapted layer:
  h = W0 x + sum_j alpha_Gj B_Gj A_Gj x + alpha_t s B_t A_t x.
  The vision code adds the same terms to the backbone's output features (the original code's choice); the
  per-layer form is the paper's equation and needs a single forward pass.
- `save_eval_model` / `load_for_inference` store the model scored after each round.

`ham` is installed in both environments with `pip install -e .`; `ham.core` and `ham.models.lm`
need only torch and numpy. `tests/test_ham.py` checks Eq. 2, which parameters train, reloading,
and that the tensor merges equal PEFT's (both codebases ship their own older `peft`).

HAM uses the baselines' LoRA size and placement (rank 8, alpha 32, dropout 0.1, on q and v)
and the paper's other settings: G_max = 2, keep 60% of weights, tau = 0.03, balanced groups,
TIES / DARE density 0.5. After each task the model is scored as the vision code does (frozen
groups weighted by their factors); after the last task each final merge (TIES, linear,
DARE-TIES) is scored on every task.

## Changes to the external code

Kept on a `ham` branch in each clone under `third_party/` (not tracked here) and exported to
`third_party/patches/O-LoRA.patch` and `third_party/patches/TreeLoRA.patch` by
`scripts/llm/export_patches.sh`; apply them to fresh clones of the commits above with `git apply`:

- Both: HAM as a method (TreeLoRA `model/Regular/HAM.py` plus hooks in `training/main.py`,
  `training/params.py`, `inference/infer_part.py`; O-LoRA hooks in `src/run_uie_lora.py`).
- O-LoRA: an optional per-process GPU memory cap (`GPU_MEM_CAP_GB`); the regularisation terms
  start as zero tensors instead of `0.`, so the trainer also runs a model without O-LoRA's paired
  layers; a DeepSpeed config with PyTorch's AdamW
  (`stage2_torch_adam.config`, which also drops CPU offload and uses small
  communication buckets without overlap, saving about 0.7 GB on one GPU); configs for long orders 4 and 5, generated the way the shipped
  order-6 configs are (the generator reproduces all 15 shipped test configs).
- TreeLoRA: FlashAttention is optional (it only patches Llama and Bloom; there is no build for
  these GPUs); an optional per-process GPU memory cap (`GPU_MEM_CAP_GB`); `--gradient_checkpointing`
  uses non-reentrant checkpointing, which also gives gradients to adapters inside a frozen model.

## Differences from the original protocols

- One GPU instead of 8 (O-LoRA) or 4 (TreeLoRA): gradient accumulation keeps the effective batch
  (64 as 2 x 32, and 32 as 1 x 32). Setup B also uses gradient checkpointing for every method, so
  that TreeLoRA fits in 9 GB; it recomputes activations and leaves the gradients unchanged.
- O-LoRA's DeepSpeed configs switch bf16 on through the legacy `"bfloat16": {"enabled": "auto"}`
  key, which Hugging Face does not resolve and DeepSpeed reads as on, so setup A trains in bf16
  (HAM included, since DeepSpeed casts the whole model). O-LoRA's original runs most likely did
  the same. After each task HAM reads its adapter and factors from DeepSpeed's fp32 master copies,
  because the model's bf16 copies round the factors to steps of about 0.008. In setup B, HAM runs without DeepSpeed: the base model is cast to bf16 and the
  adapters stay in fp32.
- Setup B uses Qwen2.5-1.5B-Instruct: Llama-3.2-1B-Instruct, TreeLoRA's default, is gated and
  this account has no access.
- O-LoRA published per-task lambda values only for long order 6. For orders 4 and 5, lambda_1
  follows the task position and lambda_2 and the epoch count follow the dataset, as in order 6.
- TreeLoRA's in-process O-LoRA never moves past adapters into the frozen `lora_A` / `lora_B`
  (that code is commented out and `r_sum` stays 0), so its orthogonality loss is always zero and
  it behaves like sequential LoRA. Faithful O-LoRA numbers come from setup A.
- TreeLoRA generates with sampling at temperature 0.1, so its scores vary slightly between runs.

## Environment

`.venv-olora` (Python 3.10, transformers 4.28) and `.venv-treelora` (transformers 4.45), both
with torch 2.7.0+cu128 (these Blackwell GPUs need CUDA 12.8) and DeepSpeed 0.16.9 installed
without compiled kernels. The machine has no CUDA toolkit, so `third_party/cuda_stub` answers
DeepSpeed's version check and compiles nothing. TreeLoRA's dataset cache needs
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` with torch >= 2.6. Models are in
`third_party/O-LoRA/initial_model/t5-large` and `third_party/TreeLoRA/PTM/`.

## Running

```bash
scripts/llm/run_olora.sh HAM 1       # setup A: method (HAM, O_LoRA, IncLoRA), order 1-6
scripts/llm/run_treelora.sh HAM 1    # setup B: method (HAM, lora, Tree_LoRA, O_LoRA, ...), order 1-6
```

Both default to GPU 1 with a 9 GB memory cap. `scripts/queue.txt` lists every run (with the vision
seeds) for `scripts/run_queue.sh`, which runs them one after another. Results go to `results/llm/olora/order<k>/<method>/`
and `results/llm/treelora/<model>/order<k>/<method>/` (`summary.json`, and for HAM one folder per final merge).
