"""Print every finished run under results/ as Markdown tables (Python standard library only).

  python scripts/summarize.py            # paper table (50 tasks), vision seeds, setup A (T5), setup B (Qwen)

Vision: mean +- standard deviation over the finished seeds of results/seeds/<config>/seed<N>/, and
of the control in results/frozen_ranpac/<config>/seed<N>/.
Language models: average accuracy over all tasks after the last task, and backward transfer (BWT)
from the accuracy right after each task was learned.
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"

# Published numbers to compare with.
# HAM arXiv v3: merging ablation (CIFAR-100, 10 tasks) and Table 1 (50 tasks); ImageNet-R from
# additional runs of the original code.
PAPER_HAM = {"ham_cifar100_10": "linear 86.44, TIES 85.66, DARE 83.43",
             "ham_cifar100_50": "71.78", "ham_cub200_50": "55.17", "ham_tinyimagenet_50": "83.29",
             "ham_imagenet_r_10": "73.45", "ham_imagenet_r_20": "70.78", "ham_imagenet_r_100": "49.44"}
# O-LoRA paper (Wang et al., 2023), T5-large, orders 1-6.
PAPER_OLORA = {1: 75.4, 2: 75.7, 3: 76.3, 4: 72.3, 5: 64.8, 6: 71.6}
ORDERS = {
    1: "dbpedia amazon yahoo agnews", 2: "dbpedia amazon agnews yahoo",
    3: "yahoo amazon agnews dbpedia",
    4: "MNLI CB WiC COPA QQP BoolQA RTE IMDB yelp amazon SST-2 dbpedia agnews MultiRC yahoo",
    5: "MultiRC BoolQA WiC MNLI CB COPA QQP RTE IMDB SST-2 dbpedia agnews yelp amazon yahoo",
    6: "yelp amazon MNLI CB COPA QQP RTE IMDB SST-2 dbpedia agnews yahoo MultiRC BoolQA WiC",
}
MERGES = ["ties", "linear", "dare_ties"]

# The paper's benchmarks, 50 tasks each (ImageNet-A replaces Tiny-ImageNet), and HAM's published
# numbers on them (arXiv v3 Table 1: average accuracy and forgetting).
BENCHMARKS = {"CIFAR-100": "ham_cifar100_50", "CUB-200": "ham_cub200_50",
              "ImageNet-R": "ham_imagenet_r_50", "ImageNet-A": "ham_imagenet_a_50"}
PAPER_TABLE1 = {"ham_cifar100_50": ("71.78 ± 2.24", "10.98 ± 0.77"), "ham_cub200_50": ("55.17 ± 1.04", "12.94 ± 1.65")}
ROWS = [("HAM, TIES", "ties"), ("HAM, linear", "linear"), ("HAM, DARE-TIES", "dare_ties"),
        ("HAM, TIES + RanPAC head", "ties + RanPAC head"), ("HAM, linear + RanPAC head", "linear + RanPAC head"),
        ("HAM, DARE-TIES + RanPAC head", "dare_ties + RanPAC head")]


def done(folder: Path) -> bool:
    status = folder / "STATUS"
    return status.exists() and status.read_text().strip() == "done"


def mean_std(values):
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def frozen_control(name):
    """Average accuracies of the control (frozen backbone + RanPAC head) over its finished seeds."""
    seeds = [s for s in sorted((ROOT / "frozen_ranpac" / name).glob("seed*")) if done(s)]
    return [json.loads((s / "merge_comparison.json").read_text())["frozen backbone + RanPAC head"]["average_accuracy"]
            for s in seeds]


def vision():
    rows = []
    names = sorted({p.name for p in (ROOT / "seeds").glob("*")} | {p.name for p in (ROOT / "frozen_ranpac").glob("*")})
    for name in names:
        config = ROOT / "seeds" / name
        seeds = [s for s in sorted(config.glob("seed*")) if done(s)]
        if not seeds:
            rows.append(f"| {name[4:]} | 0 | " + " | ".join(["-"] * 7) + f" | {mean_std(frozen_control(name))} | {PAPER_HAM.get(name, '')} |")
            continue
        merges = {}
        forgetting = []
        for seed in seeds:
            for merge, result in json.loads((seed / "merge_comparison.json").read_text()).items():
                merges.setdefault(merge, []).append(result["average_accuracy"])
            forgetting.append(json.loads((seed / "forgetting.json").read_text())["average"])
        cells = [mean_std(merges.get(m + head, [])) for m in ["ties", "linear", "dare_ties"]
                 for head in ["", " + RanPAC head"]]
        rows.append(f"| {config.name[4:]} | {len(seeds)} | " + " | ".join(cells)
                    + f" | {mean_std(forgetting)} | {mean_std(frozen_control(name))} | {PAPER_HAM.get(name, '')} |")
    print("## Vision (HAM, seeds 0-2)\n")
    print("Each final merge with the linear head and with the RanPAC head (+ RanPAC). Control: the")
    print("frozen pretrained backbone with the RanPAC head, no adapters.\n")
    print("| Setting | Seeds | TIES | + RanPAC | Linear | + RanPAC | DARE-TIES | + RanPAC | Forgetting | Control | Paper |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows) + "\n")


def paper_table():
    """The paper's main table: every benchmark at 50 tasks, average accuracy (AA) and forgetting (FM).

    FM of a final merge: for every task but the last, the accuracy right after it was learned minus
    the merged model's accuracy on it, averaged. It needs the linear head, which is the head used
    during training, so it is left out for the RanPAC head and the control.
    """
    table = {label: [] for label, _ in ROWS}
    table["Frozen backbone + RanPAC head (control)"] = []
    table["HAM (paper)"] = []
    for name in BENCHMARKS.values():
        seeds = [s for s in sorted((ROOT / "seeds" / name).glob("seed*")) if done(s)]
        runs = [(json.loads((s / "merge_comparison.json").read_text()),
                 json.loads((s / "accuracy_matrix.json").read_text())) for s in seeds]
        for label, merge in ROWS:
            accs = [merges[merge]["average_accuracy"] for merges, _ in runs]
            fm = [statistics.mean(matrix[t][t] - merges[merge]["per_task_accuracy"][t] for t in range(len(matrix) - 1))
                  for merges, matrix in runs] if "RanPAC" not in merge else []
            table[label] += [mean_std(accs), mean_std(fm)]
        table["Frozen backbone + RanPAC head (control)"] += [mean_std(frozen_control(name)), "-"]
        table["HAM (paper)"] += list(PAPER_TABLE1.get(name, ("-", "-")))
    print("## Paper benchmarks, 50 tasks (seeds 0-2): average accuracy (AA) and forgetting (FM), %\n")
    print("| Method | " + " | ".join(f"{b} AA | {b} FM" for b in BENCHMARKS) + " |")
    print("|---" * (2 * len(BENCHMARKS) + 1) + "|")
    for label, cells in table.items():
        print(f"| {label} | " + " | ".join(cells) + " |")
    print()


def matrix_summary(matrix):
    """Final average accuracy and BWT of a lower-triangular accuracy matrix (rows: after task i)."""
    final = matrix[-1]
    bwt = statistics.mean(final[i] - matrix[i][i] for i in range(len(final) - 1)) if len(final) > 1 else 0.0
    return statistics.mean(final), bwt


def olora_accs(path: Path, tasks, prefix="predict"):
    result = json.loads(path.read_text())
    return [result[f"{prefix}_exact_match_for_{t}"] for t in tasks]


def setup_a():
    print("## Setup A: O-LoRA's code, T5-large (exact match, %)\n")
    print("| Order | Tasks | O-LoRA (paper) | O-LoRA (ours) | IncLoRA | HAM, groups | HAM TIES | HAM linear | HAM DARE-TIES |")
    print("|---|---|---|---|---|---|---|---|---|")
    for order, names in ORDERS.items():
        tasks = names.split()
        last = f"{len(tasks)}-{tasks[-1]}"
        cells = []
        for method in ["O_LoRA", "IncLoRA", "HAM"]:
            folder = ROOT / "llm/olora" / f"order{order}" / method
            if not done(folder):
                cells.append("-")
                continue
            diag = [olora_accs(folder / f"{k}-{t}" / "predict_results.json", [t])[0] for k, t in enumerate(tasks, 1)]
            final = olora_accs(folder / last / "predict_results.json", tasks)
            bwt = statistics.mean(final[i] - diag[i] for i in range(len(tasks) - 1))
            cells.append(f"{statistics.mean(final):.2f} (BWT {bwt:+.1f})")
            if method == "HAM":
                for merge in MERGES:
                    accs = olora_accs(folder / last / f"predict_{merge}_results.json", tasks, f"predict_{merge}")
                    cells.append(f"{statistics.mean(accs):.2f}")
        cells += ["-"] * (6 - len(cells))
        print(f"| {order} | {len(tasks)} | {PAPER_OLORA[order]} | " + " | ".join(cells) + " |")
    print()


def setup_b(model="Qwen2.5-1.5B-Instruct"):
    print(f"## Setup B: TreeLoRA's code, {model} (accuracy, %)\n")
    print("| Order | Tasks | SeqLoRA | TreeLoRA | HAM, groups | HAM TIES | HAM linear | HAM DARE-TIES |")
    print("|---|---|---|---|---|---|---|---|")
    for order, names in ORDERS.items():
        cells = []
        for method in ["lora", "Tree_LoRA", "HAM"]:
            folder = ROOT / "llm/treelora" / model / f"order{order}" / method
            if not done(folder):
                cells.append("-")
                continue
            summary = json.loads((folder / "summary.json").read_text())
            final, bwt = matrix_summary(summary["matrix"])
            cells.append(f"{final:.2f} (BWT {bwt:+.1f})")
            if method == "HAM":
                for merge in MERGES:
                    path = folder / f"final_{merge}" / "summary.json"
                    cells.append(f"{json.loads(path.read_text())['final_average_accuracy']:.2f}" if path.exists() else "-")
        cells += ["-"] * (6 - len(cells))
        print(f"| {order} | {len(names.split())} | " + " | ".join(cells) + " |")
    print()


if __name__ == "__main__":
    paper_table()
    vision()
    setup_a()
    setup_b()
