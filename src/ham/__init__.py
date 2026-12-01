"""HAM: Hierarchical Adapters Merging for Scalable Continual Learning.

    core.py         HAM on plain tensors: pruning, similarity, grouping during training, final merges
    methods/        continual-learning methods for vision: HAM (ham.py) and the frozen-backbone RanPAC control
    models/         ViT backbones, the RanPAC head, HAM's LoRA layers for language models (lm.py)
    utils/          configs, datasets and benchmarks, results, performance monitoring
    merge_utils.py  PEFT 0.15.2's merge functions, vendored unchanged

Importing `ham` or `ham.core` needs only torch and numpy, so the language-model code can use
them inside other codebases; `ham.methods` needs the vision dependencies (timm, peft, avalanche).
"""
