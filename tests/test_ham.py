"""Checks that the HAM reconstruction behaves as described.

    .venv/bin/python tests/test_ham.py          (from the repository root)

Uses an untrained ViT-Tiny on CPU, so it needs no data and no downloads.

    1. vision method: concatenation, similarity, pruning, grouping, final merges, parameter counts
    2. ham.core's tensor merges (used for language models) equal the vision code's PEFT merges
    3. RanPAC head
    4. HAM's LoRA layers for language models
"""
import math
import sys
import tempfile
from copy import deepcopy

import timm
import torch
import torch.nn as nn

from ham import core
from ham.methods.ham import HAM, delta_w, from_tensors, lora_modules, lora_rank, new_lora, to_tensors
from ham.models import lm as ham_lm
from ham.models.ranpac import RanPACHead

torch.manual_seed(0)
ATOL, RTOL = 1e-5, 1e-4


# ======================================================================================
# 1. Vision method
# ======================================================================================

def make_ham(num_tasks=4, **method_overrides):
    base = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
    config = {
        "device": "cpu",
        "num_classes": 10,
        "dataset": {"name": "cifar100", "data_path": ".", "num_tasks": num_tasks},
        "training": {"epochs": 1, "batch_size": 4, "lr": 1e-3},
        "active_method": {
            "name": "ham",
            "rank": 4,
            "num_groups": 2,
            "top_k_ratio": 0.6,
            "similarity_threshold": 0.03,
            **method_overrides,
        },
    }
    return HAM(base, config)


def frozen(adapter):
    copy = deepcopy(adapter).eval()
    for p in copy.parameters():
        p.requires_grad = False
    return copy


def random_adapter(ham, seed, rank=None):
    adapter = new_lora(ham.base_model, rank or ham.settings.rank)
    gen = torch.Generator().manual_seed(seed)
    for module in lora_modules(adapter).values():
        for weight in (module.lora_A["default"].weight, module.lora_B["default"].weight):
            weight.data = torch.randn(weight.shape, generator=gen) * 0.1
    return frozen(adapter)


def near_copy(ham, adapter, seed, eps):
    """A copy of `adapter` with Gaussian noise of std `eps` added to every LoRA weight."""
    copy = frozen(adapter)
    gen = torch.Generator().manual_seed(seed)
    for module in lora_modules(copy).values():
        for weight in (module.lora_A["default"].weight, module.lora_B["default"].weight):
            weight.data = weight.data + eps * torch.randn(weight.shape, generator=gen)
    return copy


def deltas(adapter):
    return {name: delta_w(m) for name, m in lora_modules(adapter).items()}


def reference_prune(weight, k_ratio):
    """The original code's pruning of one LoRA matrix: keep the weights whose magnitude is at least
    the k-th largest, k = k_ratio * size."""
    k = int(k_ratio * weight.numel())
    if k <= 0:
        return torch.zeros_like(weight)
    threshold = torch.topk(weight.abs().flatten(), k)[0][-1]
    return weight * (weight.abs() >= threshold)


def pruned_deltas(ham, adapter):
    k = ham.settings.top_k_ratio
    return {name: m.scaling["default"] * (reference_prune(m.lora_B["default"].weight.float(), k)
                                          @ reference_prune(m.lora_A["default"].weight.float(), k))
            for name, m in lora_modules(adapter).items()}


def similarity(a, b):
    return core.similarity(to_tensors(a), to_tensors(b), "last")


def assert_deltas_close(actual, expected, what):
    assert actual.keys() == expected.keys(), f"{what}: layer names differ"
    for name in actual:
        assert torch.allclose(actual[name], expected[name], atol=ATOL, rtol=RTOL), f"{what}: mismatch at {name}"


def assign_all(ham, adapters, alphas):
    for task_id, (adapter, alpha) in enumerate(zip(adapters, alphas)):
        ham._assign_to_group(task_id, adapter, alpha)
        assert all(len(g["tasks"]) >= 1 for g in ham.groups)
        assert len(ham.groups) <= ham.settings.num_groups


def check_groups_match_members(ham, adapters, alphas):
    pruned = [pruned_deltas(ham, a) for a in adapters]
    for g in ham.groups:
        assert g["rank"] == ham.settings.rank * len(g["tasks"])
        expected = {n: sum(pruned[t][n] for t in g["tasks"]) for n in pruned[0]}
        assert_deltas_close(deltas(g["adapter"]), expected, "group adapter = concatenation of members")
        mean_alpha = sum(alphas[t] for t in g["tasks"]) / len(g["tasks"])
        assert abs(g["alpha_param"].item() - mean_alpha) < 1e-5, "Eq. 4: mean of member factors"


# ----------------------------------------------------------------------------


def concat_adapters(ham, adapters, scales=None):
    return from_tensors(ham.base_model, ham.device, [to_tensors(a) for a in adapters], scales)


def test_concat_is_weighted_sum():
    ham = make_ham()
    a, b = random_adapter(ham, 1), random_adapter(ham, 2, rank=8)
    c = concat_adapters(ham, [a, b], scales=[0.3, 1.7])
    assert lora_rank(c) == 12
    da, db = deltas(a), deltas(b)
    assert_deltas_close(deltas(c), {n: 0.3 * da[n] + 1.7 * db[n] for n in da}, "concat (Eq. 6)")


def test_similarity_is_abs_cosine_of_delta_w():
    ham = make_ham()
    a, b = random_adapter(ham, 3), random_adapter(ham, 4)
    neg_a = concat_adapters(ham, [a], scales=[-1.0])
    assert abs(similarity(a, a) - 1.0) < 1e-5
    assert abs(similarity(a, neg_a) - 1.0) < 1e-5, "Eq. 3 uses |cos|"
    s_ab = similarity(a, b)
    assert abs(s_ab - similarity(b, a)) < 1e-7
    assert 0.0 <= s_ab < 0.5
    s_group = similarity(a, concat_adapters(ham, [a, b]))
    assert s_ab < s_group <= 1.0, "works across ranks"


def test_pruning_keeps_top_k():
    ham = make_ham()
    adapter = random_adapter(ham, 5)
    pruned = core.prune_top_k(to_tensors(adapter), 0.6)
    original = to_tensors(adapter)
    for name, (A, B) in pruned.items():
        for weight, unpruned in zip((A, B), original[name]):
            kept = (weight != 0).float().mean().item()
            assert abs(kept - 0.6) < 0.01, f"kept fraction {kept:.3f}"
            assert torch.equal(weight, reference_prune(unpruned, 0.6)), "same rule as the original code"


def test_balanced_groups_respect_capacity():
    ham = make_ham(num_tasks=6)
    assert ham.task_groups.max_group_size == math.ceil(6 / 2) == 3
    alphas = [1.0, 0.5, 2.0, 1.5, 0.8, 1.2]
    adapters = [random_adapter(ham, s) for s in range(10, 16)]
    assign_all(ham, adapters, alphas)
    assert sorted(len(g["tasks"]) for g in ham.groups) == [3, 3], [g["tasks"] for g in ham.groups]
    assert sorted(t for g in ham.groups for t in g["tasks"]) == list(range(6))
    check_groups_match_members(ham, adapters, alphas)


def test_displacement_moves_the_least_similar_member():
    """A full group swaps its least similar member for a closer newcomer."""
    ham = make_ham(num_tasks=6, similarity_threshold=0.0)  # every group passes tau, capacity 3
    a = random_adapter(ham, 20)
    a2 = near_copy(ham, a, 21, eps=0.02)   # very close to a
    b = near_copy(ham, a, 22, eps=0.3)     # loosely related: the weakest member
    c = near_copy(ham, a, 23, eps=0.02)    # very close to a: should displace b
    alphas = [1.0, 2.0, 3.0, 4.0]
    adapters = [a, a2, b, c]
    assign_all(ham, adapters, alphas)

    memberships = sorted(tuple(g["tasks"]) for g in ham.groups)
    assert memberships == [(0, 1, 3), (2,)], memberships
    assert ham.task_to_group[0] == ham.task_to_group[1] == ham.task_to_group[3] != ham.task_to_group[2]
    check_groups_match_members(ham, adapters, alphas)


def test_main_text_rule_has_no_capacity_and_never_moves_tasks():
    ham = make_ham(num_tasks=4, similarity_threshold=0.0, grouping="main_text")
    a = random_adapter(ham, 20)
    adapters = [a] + [near_copy(ham, a, 30 + i, eps=0.02) for i in range(3)]
    alphas = [1.0, 1.0, 1.0, 1.0]
    assign_all(ham, adapters, alphas)
    assert [g["tasks"] for g in ham.groups] == [[0, 1, 2, 3]], "no capacity, no displacement"
    check_groups_match_members(ham, adapters, alphas)


def merge_weights(ham):
    return core.scales_and_weights([g["alpha_param"].item() for g in ham.groups], ham.settings.merge_weighting)


def factors(ham):
    """(scale_i * weight_i) per group, as used by the merge."""
    scales, weights = merge_weights(ham)
    return [s_ * w for s_, w in zip(scales, weights)]


def test_merge_weights_are_normalized_alphas():
    assert core.scales_and_weights([1.0, 3.0], "normalized_alpha") == ([1.0, 1.0], [0.25, 0.75])
    assert core.scales_and_weights([1.0, 3.0], "paper_text") == ([1.0, 3.0], [0.5, 0.5])
    assert core.scales_and_weights([1.0, 3.0], "equal") == ([1.0, 1.0], [0.5, 0.5])
    assert make_ham(merge_weighting="paper_text").settings.merge_weighting == "paper_text"


def test_exact_final_merge():
    for weighting in ("normalized_alpha", "paper_text", "equal"):
        ham = make_ham(num_tasks=4, final_merge_type="exact", merge_weighting=weighting)
        alphas = [1.0, 0.7, 1.2, 0.9]
        adapters = [random_adapter(ham, s) for s in (40, 41, 42, 43)]
        assign_all(ham, adapters, alphas)
        ham.perform_final_merge(scenario=None)
        group_deltas = [deltas(g["adapter"]) for g in ham.groups]
        f = factors(ham)
        if weighting == "paper_text":
            m = len(ham.groups)
            assert all(abs(fi - g["alpha_param"].item() / m) < 1e-7 for fi, g in zip(f, ham.groups)), "Eq. 7"
        elif weighting == "equal":
            assert all(abs(fi - 1 / len(ham.groups)) < 1e-7 for fi in f)
        else:
            total = sum(g["alpha_param"].item() for g in ham.groups)
            assert all(abs(fi - g["alpha_param"].item() / total) < 1e-7 for fi, g in zip(f, ham.groups))
        expected = {n: sum(fi * d[n] for fi, d in zip(f, group_deltas)) for n in group_deltas[0]}
        assert_deltas_close(deltas(ham.merged_model), expected, f"exact merge ({weighting})")
        assert ham.forward_merged(torch.randn(2, 3, 224, 224)).shape == (2, ham.feature_dim)


def peft_linear_expected(ham):
    """PEFT same-rank linear merge: dW = (sum_i sqrt(w_i) s_i B_i)(sum_j sqrt(w_j) A_j)."""
    rank = max(g["rank"] for g in ham.groups)
    scales, weights = merge_weights(ham)
    expected = {}
    for g, scale, weight in zip(ham.groups, scales, weights):
        for n, (A, B) in to_tensors(g["adapter"]).items():
            pad = rank - A.shape[0]
            A = torch.cat([A, A.new_zeros(pad, A.shape[1])], dim=0) * weight ** 0.5
            B = torch.cat([B, B.new_zeros(B.shape[0], pad)], dim=1) * scale * weight ** 0.5
            sum_a, sum_b = expected.get(n, (0, 0))
            expected[n] = (sum_a + A, sum_b + B)
    return {n: sum_b @ sum_a for n, (sum_a, sum_b) in expected.items()}


def test_peft_linear_final_merge_balanced():
    ham = make_ham(num_tasks=4, final_merge_type="linear")
    adapters = [random_adapter(ham, s) for s in (50, 51, 52, 53)]
    assign_all(ham, adapters, [1.0, 0.7, 1.2, 0.9])
    assert [len(g["tasks"]) for g in ham.groups] == [2, 2]
    ham.perform_final_merge(scenario=None)
    assert lora_rank(ham.merged_model) == 2 * ham.settings.rank, "r_merged = m * r"
    assert_deltas_close(deltas(ham.merged_model), peft_linear_expected(ham), "PEFT linear merge")


def test_peft_linear_final_merge_paper_text_weighting():
    ham = make_ham(num_tasks=4, final_merge_type="linear", merge_weighting="paper_text")
    assign_all(ham, [random_adapter(ham, s) for s in (54, 55, 56, 57)], [1.0, 0.6, 1.4, 0.9])
    ham.perform_final_merge(scenario=None)
    assert_deltas_close(deltas(ham.merged_model), peft_linear_expected(ham), "PEFT linear, paper_text")


def test_peft_linear_final_merge_pads_unequal_groups():
    ham = make_ham(num_tasks=3, similarity_threshold=0.0, grouping="main_text", final_merge_type="linear")
    a = random_adapter(ham, 60)
    ham._assign_to_group(0, a, 1.0)
    ham._assign_to_group(1, near_copy(ham, a, 61, eps=0.02), 0.8)
    # Force a second, smaller group so the two group ranks differ.
    groups = ham.task_groups
    groups.task_alphas[2] = 1.3
    groups.task_loras[2] = core.prune_top_k(to_tensors(random_adapter(ham, 62)), 0.6)
    ham._sync_groups([groups._open_group(2)])
    ham.perform_final_merge(scenario=None)
    assert sorted(g["rank"] for g in ham.groups) == [4, 8]
    assert lora_rank(ham.merged_model) == 8
    assert_deltas_close(deltas(ham.merged_model), peft_linear_expected(ham), "padded PEFT linear merge")


def balanced_ham(**overrides):
    ham = make_ham(num_tasks=4, **overrides)
    assign_all(ham, [random_adapter(ham, s) for s in (70, 71, 72, 73)], [1.0, 0.7, 1.2, 0.9])
    return ham


def truncate(delta, rank):
    U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
    return U[:, :rank] @ torch.diag(S[:rank]) @ Vh[:rank]


def test_every_final_merge_type_runs():
    ham = balanced_ham(final_merge_density={"dare_ties": 0.7, "dare_linear": 0.7, "dare_ties_svd": 0.7,
                                            "dare_linear_svd": 0.7, "magnitude_prune": 0.7,
                                            "magnitude_prune_svd": 0.7})
    group_rank = max(g["rank"] for g in ham.groups)
    for merge_type in core.ALL_MERGES:
        merged = ham._merge_groups(merge_type)
        expected_rank = sum(g["rank"] for g in ham.groups) if merge_type == "exact" else group_rank
        assert lora_rank(merged) == expected_rank, (merge_type, lora_rank(merged))
        ham.merged_model = merged
        assert torch.isfinite(ham.forward_merged(torch.randn(2, 3, 224, 224))).all(), merge_type


def test_svd_merge_is_truncated_task_arithmetic():
    ham = balanced_ham()
    merged = ham._merge_groups("svd")
    rank = lora_rank(merged)
    group_deltas = [deltas(g["adapter"]) for g in ham.groups]
    f = factors(ham)
    expected = {n: truncate(sum(fi * d[n] for fi, d in zip(f, group_deltas)), rank) for n in group_deltas[0]}
    assert_deltas_close(deltas(merged), expected, "svd merge")


def test_magmax_keeps_largest_magnitude_then_truncates():
    ham = balanced_ham()
    merged = ham._merge_groups("magmax")
    rank = lora_rank(merged)
    group_deltas = [deltas(g["adapter"]) for g in ham.groups]
    f = [len(ham.groups) * fi for fi in factors(ham)]
    expected = {}
    for n in group_deltas[0]:
        stacked = torch.stack([fi * d[n] for fi, d in zip(f, group_deltas)])
        pick = stacked.abs().argmax(dim=0, keepdim=True)
        expected[n] = truncate(stacked.gather(0, pick).squeeze(0), rank)
    assert_deltas_close(deltas(merged), expected, "magmax merge")


def test_final_merges_are_seeded_and_leave_the_random_state_alone():
    ham = balanced_ham(final_merge_density=0.5)
    state = torch.random.get_rng_state()
    first = deltas(ham._merge_groups("dare_ties"))
    assert torch.equal(state, torch.random.get_rng_state()), "merging must not consume the global random state"
    torch.rand(10)   # a different global state must not change DARE's masks
    second = deltas(ham._merge_groups("dare_ties"))
    assert all(torch.equal(first[n], second[n]) for n in first), "DARE masks depend only on the run's seed"


def test_density_per_merge_type():
    density = make_ham(final_merge_density={"dare_ties": 0.5}).settings.final_merge_density
    assert core.density_for("dare_ties", density) == 0.5 and core.density_for("ties", density) == 1.0
    assert core.density_for("ties", make_ham(final_merge_density=0.3).settings.final_merge_density) == 0.3


def test_orthogonality_grouping_runs():
    ham = make_ham(num_tasks=4, orthogonality_grouping=True)
    assign_all(ham, [random_adapter(ham, s) for s in (80, 81, 82, 83)], [1.0] * 4)
    assert sorted(len(g["tasks"]) for g in ham.groups) == [2, 2]


def test_parameter_counts_reflect_pruning():
    ham = make_ham(num_tasks=4)
    assign_all(ham, [random_adapter(ham, s) for s in (90, 91, 92)], [1.0, 1.0, 1.0])
    stats = ham._count_parameters_before_merge()
    per_adapter = sum(
        m.lora_A["default"].weight.numel() + m.lora_B["default"].weight.numel()
        for m in lora_modules(new_lora(ham.base_model, ham.settings.rank)).values()
    )
    assert stats["group_adapter_params"] == 3 * per_adapter
    ratio = stats["group_adapter_nonzero_params"] / stats["group_adapter_params"]
    assert abs(ratio - 0.6) < 0.01, f"non-zero ratio {ratio:.3f} (Table 4: 5.90M -> 3.54M)"


# ======================================================================================
# 2. ham.core's tensor merges equal PEFT's
# ======================================================================================

def check_merge(merge_type, weighting="normalized_alpha", density=0.5):
    # 5 tasks with capacity 3: groups of 3 and 2 tasks, so same-rank merges need zero-padding.
    ham = make_ham(num_tasks=5, final_merge_type=merge_type, merge_weighting=weighting,
                   final_merge_density=density, similarity_threshold=0.0)
    assign_all(ham, [random_adapter(ham, 40 + i) for i in range(5)], [1.0, 0.7, 1.3, 0.9, 1.1])
    assert sorted(len(g["tasks"]) for g in ham.groups) == [2, 3]
    expected = deltas(ham._merge_groups(merge_type))                                  # PEFT
    merged = core.merge_groups(ham.task_groups, merge_type, weighting, density)   # tensors
    for name, d in expected.items():
        A, B = merged[name]
        assert torch.allclose(B @ A, d, atol=ATOL, rtol=RTOL), (merge_type, weighting, name)


def test_tensor_merges_match_peft():
    for merge_type in ("linear", "ties", "magnitude_prune", "exact", "magmax"):
        for weighting in core.WEIGHTINGS:
            check_merge(merge_type, weighting)
    # DARE draws random masks; with density 1 they keep everything, so both sides are deterministic.
    check_merge("dare_ties", density=1.0)
    check_merge("dare_linear", density=1.0)


def test_hamcore_state_round_trip():
    saved = core.HAMCore(num_tasks=4, similarity_threshold=0.0, merge_density=0.5, log=lambda *_: None)
    ham = make_ham(num_tasks=4)
    for t in range(4):
        saved.add_task(t, to_tensors(random_adapter(ham, 70 + t)), 1.0 + 0.1 * t)
    again = core.HAMCore.from_state_dict(saved.state_dict(), log=lambda *_: None)
    assert again.groups == saved.groups and again.task_alphas == saved.task_alphas
    a, b = saved.merge("ties"), again.merge("ties")
    assert all(torch.equal(a[n][0], b[n][0]) and torch.equal(a[n][1], b[n][1]) for n in a)


# ======================================================================================
# 3. RanPAC head
# ======================================================================================

def ranpac_tasks(gen, n=120, d=16):
    return [(torch.randn(n, d, generator=gen), torch.randint(0, 2, (n,), generator=gen)),
            (torch.randn(n, d, generator=gen), torch.randint(2, 4, (n,), generator=gen))]


def test_ranpac_head_is_ridge_regression_on_all_statistics():
    import torch.nn.functional as F
    tasks = ranpac_tasks(torch.Generator().manual_seed(0))
    head = RanPACHead(num_classes=6, proj_dim=64, seed=0)
    for feats, labels in tasks:
        head.update(feats, labels)
    assert head.num_updates == 2 and head._Wout is None, "solved lazily"
    scores = head.logits(torch.randn(5, 16))
    assert head.ridge in head.lambdas
    assert torch.isinf(scores[:, 4:]).all() and torch.isfinite(scores[:, :4]).all(), "unseen classes get -inf"

    W = torch.randn(16, 64, generator=torch.Generator().manual_seed(0))
    H = torch.cat([F.relu(f @ W) for f, _ in tasks]).double()
    Y = F.one_hot(torch.cat([l for _, l in tasks]), 6).double()
    expected = torch.linalg.solve(H.T @ H + head.ridge * torch.eye(64, dtype=torch.float64), H.T @ Y).float()
    assert torch.allclose(head._Wout, expected, atol=1e-4, rtol=1e-4), "W_out = (G + lambda I)^-1 Q, all samples"


def test_ranpac_ridge_is_chosen_on_all_tasks_held_out_samples():
    import torch.nn.functional as F
    lambdas = [10.0 ** e for e in range(-2, 5)]
    for n in (40, 200):                       # fewer / more fitting samples than random features
        tasks = ranpac_tasks(torch.Generator().manual_seed(1), n=n)
        head = RanPACHead(num_classes=6, proj_dim=64, lambdas=lambdas, seed=3)
        for feats, labels in tasks:
            head.update(feats, labels)
        W = torch.randn(16, 64, generator=torch.Generator().manual_seed(3))
        fit, val = [], []
        for t, (feats, labels) in enumerate(tasks):
            tr, va = head.split(len(feats), t)
            H, Y = F.relu(feats @ W).double(), F.one_hot(labels, 6).double()
            fit.append((H[tr], Y[tr]))
            val.append((H[va], Y[va]))
        Ht, Yt = (torch.cat(x) for x in zip(*fit))
        Hv, Yv = (torch.cat(x) for x in zip(*val))
        direct = []
        for lam in lambdas:
            Wl = torch.linalg.solve(Ht.T @ Ht + lam * torch.eye(64, dtype=torch.float64), Ht.T @ Yt)
            direct.append((Hv @ Wl - Yv)[:, :4].pow(2).mean().item())     # seen classes only
        assert torch.allclose(torch.tensor(head.ridge_mses()), torch.tensor(direct), rtol=1e-6, atol=1e-9)
        head.solve()
        assert head.ridge == lambdas[direct.index(min(direct))]
        assert len(Ht) + len(Hv) == 2 * n and all(len(v) > 0 for v, _ in val)


def test_ranpac_head_through_ham():
    from types import SimpleNamespace
    from torch.utils.data import DataLoader, TensorDataset
    ham = make_ham(num_tasks=2, ranpac_head=True, ranpac_proj_dim=64)
    assign_all(ham, [random_adapter(ham, 95), random_adapter(ham, 96)], [1.0, 0.8])
    images = torch.randn(8, 3, 224, 224)
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    dataset = TensorDataset(images, labels, torch.zeros(8, dtype=torch.long))
    ham._ranpac_update(DataLoader(dataset, batch_size=4))
    assert int(ham.ranpac._n.sum().item()) == 8 and ham.ranpac.num_updates == 1
    merged = ham._merge_groups(ham.settings.final_merge_type)
    scenario = SimpleNamespace(test_stream=[SimpleNamespace(dataset=dataset)] * ham.num_tasks)
    for head in ("linear", "ranpac"):
        accuracies = ham._accuracies(merged, scenario, head=head)
        assert len(accuracies) == ham.num_tasks and all(0.0 <= a <= 100.0 for a in accuracies)


# ======================================================================================
# 4. LoRA layers for language models
# ======================================================================================

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(6, 5), nn.Linear(5, 4)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def random_groups(layers, n=2, rank=3):
    return [{name: (torch.randn(rank, l.base.in_features), torch.randn(l.base.out_features, rank))
             for name, l in layers.items()} for _ in range(n)]


def test_forward_is_eq2():
    torch.manual_seed(0)
    model = Net()
    base = [m.weight.detach().clone() for m in (model.fc1, model.fc2)]
    layers, ctrl = ham_lm.inject(model, ["fc1", "fc2"], r=2, lora_alpha=4, dropout=0.1, max_groups=2)
    model.eval()
    groups = random_groups(layers)
    ham_lm.install_groups(layers, ctrl, groups, [0.5, 1.5])
    with torch.no_grad():
        for layer in layers.values():
            layer.lora_B.normal_()
        ctrl.alpha_task.fill_(0.8)
    x = torch.randn(7, 6)
    h = x
    for i, (name, layer) in enumerate(layers.items()):
        dW = sum(a * (groups[j][name][1] @ groups[j][name][0]) for j, a in enumerate([0.5, 1.5]))
        dW = dW + 0.8 * layer.scaling * (layer.lora_B @ layer.lora_A)
        h = h @ (base[i] + dW).t() + layer.base.bias
        if i == 0:
            h = torch.relu(h)
    assert torch.allclose(model(x), h, atol=1e-5)


def test_only_current_adapter_and_factors_train():
    model = Net()
    layers, ctrl = ham_lm.inject(model, ["fc1", "fc2"], r=2, lora_alpha=4, dropout=0.0, max_groups=2)
    ham_lm.install_groups(layers, ctrl, random_groups(layers), [1.0, 1.0])
    with torch.no_grad():
        for layer in layers.values():
            layer.lora_B.normal_()
    model.train()
    model(torch.randn(3, 6)).sum().backward()
    params = ham_lm.trainable_parameters(layers, ctrl)
    assert all(p.grad is not None for p in params)
    assert all(not p.requires_grad for n, p in model.named_parameters() if ".base." in n)


def test_saved_eval_model_reloads_identically():
    torch.manual_seed(1)
    model = Net()
    config = dict(target_modules=["fc1", "fc2"], r=2, lora_alpha=4, dropout=0.1, max_groups=2)
    layers, ctrl = ham_lm.inject(model, **config)
    groups, alphas = random_groups(layers), [0.7, 1.2]
    ham_lm.install_groups(layers, ctrl, groups, alphas)
    ham_lm.set_mode(layers, use_task=False)
    model.eval()
    x = torch.randn(4, 6)
    with tempfile.TemporaryDirectory() as tmp:
        ham_lm.save_eval_model(tmp, config, groups, alphas, kind="groups")
        fresh = Net()
        fresh.load_state_dict({k.replace(".base.", "."): v for k, v in model.state_dict().items()
                               if "lora_" not in k and "group_" not in k and "ham_controller" not in k})
        ham_lm.load_for_inference(fresh, tmp, log=lambda *_: None)
    fresh.eval()
    assert torch.allclose(model(x), fresh(x), atol=1e-6)


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # report every failure, then exit non-zero
            failed += 1
            print(f"FAIL {test.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
