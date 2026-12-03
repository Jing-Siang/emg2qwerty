"""Summarize baseline vs TDS+BiLSTM runs into report tables and a figure.

Scans logs/*/*/ for 40-epoch single_user runs, reads each run's Hydra overrides
and TensorBoard scalars, and writes to results/:
  - runs.csv            one row per run (final val/test metrics of the best checkpoint)
  - summary.md          main table (mean ± std over seeds), ablations, error breakdown
  - val_cer_curves.png  val CER per epoch, mean ± std band over seeds (also .pdf)

The repo's DER/IER columns are swapped (metrics.py calls
editops(prediction, target)), so here: deletions = IER, insertions = DER.

Usage: python scripts/summarize_hybrid_runs.py
"""

import csv
import glob
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
DEFAULT_SEED = 1501
EPOCHS = 40

# Light-mode categorical slots 1-2 (blue, orange): a colorblind-safe pair.
COLORS = {"Baseline TDS": "#257de0", "TDS + BiLSTM": "#f47230"}


def parse_overrides(run_dir: Path) -> dict[str, str]:
    path = run_dir / "hydra_configs" / "overrides.yaml"
    if not path.exists():
        return {}
    return dict(o.split("=", 1) for o in (yaml.safe_load(path.read_text()) or []))


def label_run(ov: dict[str, str]) -> tuple[str, str] | None:
    """Returns (model_name, variant) or None if the run is not part of the study."""
    if ov.get("trainer.max_epochs") != str(EPOCHS) or ov.get("user") != "single_user":
        return None
    if ov.get("model", "tds_conv_ctc") == "tds_conv_ctc":
        return "Baseline TDS", "default"
    if ov["model"] == "tds_bilstm_ctc":
        if ov.get("module.lstm_hidden_size") == "128":
            return "TDS + BiLSTM", "hidden 128"
        if ov.get("module.bidirectional", "true").lower() == "false":
            return "TDS + BiLSTM", "unidirectional"
        if any(k.startswith("module.") for k in ov):
            return None  # some other ablation; not in the tables
        return "TDS + BiLSTM", "default"
    return None


def read_scalars(run_dir: Path) -> dict:
    """Per-epoch curves from the training events file; final val/test metrics
    (best checkpoint) from the separate validate/test events files."""
    out = {"curve": {}, "val": {}, "test": {}}
    for f in sorted(glob.glob(str(run_dir / "lightning_logs" / "*" / "events*"))):
        ea = EventAccumulator(f)
        ea.Reload()
        tags = ea.Tags()["scalars"]
        if "test/CER" in tags:
            out["test"] = {t.split("/")[1]: ea.Scalars(t)[-1].value for t in tags if t.startswith("test/")}
        elif "train/loss" in tags:
            for t in ("val/CER", "train/CER"):
                if t in tags:
                    out["curve"][t] = [e.value for e in ea.Scalars(t)]
        elif "val/CER" in tags:
            out["val"] = {t.split("/")[1]: ea.Scalars(t)[-1].value for t in tags if t.startswith("val/")}
    return out


def num_params(model: str, variant: str) -> str:
    return {
        ("Baseline TDS", "default"): "5.29M",
        ("TDS + BiLSTM", "default"): "8.95M",
        ("TDS + BiLSTM", "hidden 128"): "6.56M",
        ("TDS + BiLSTM", "unidirectional"): "6.82M",
    }[(model, variant)]


def fmt(values: list[float]) -> str:
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{np.mean(values):.2f} ± {np.std(values, ddof=1):.2f}"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    runs = []
    for run_dir in sorted(Path(ROOT / "logs").glob("*/*/")):
        ov = parse_overrides(run_dir)
        label = label_run(ov)
        if label is None:
            continue
        s = read_scalars(run_dir)
        if not s["test"] or not s["val"]:
            print(f"skip (incomplete): {run_dir}")
            continue
        runs.append({
            "model": label[0], "variant": label[1],
            "seed": int(ov.get("seed", DEFAULT_SEED)),
            "dir": str(run_dir.relative_to(ROOT)), **s,
        })

    # runs.csv
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "variant", "seed", "val_CER", "test_CER", "test_sub",
                    "test_del", "test_ins", "val_sub", "val_del", "val_ins",
                    "train_CER_last", "log_dir"])
        for r in runs:
            v, t = r["val"], r["test"]
            w.writerow([r["model"], r["variant"], r["seed"], f"{v['CER']:.3f}", f"{t['CER']:.3f}",
                        f"{t['SER']:.3f}", f"{t['IER']:.3f}", f"{t['DER']:.3f}",
                        f"{v['SER']:.3f}", f"{v['IER']:.3f}", f"{v['DER']:.3f}",
                        f"{r['curve']['train/CER'][-1]:.3f}", r["dir"]])

    groups = defaultdict(list)
    for r in runs:
        groups[(r["model"], r["variant"])].append(r)

    lines = ["# Results: baseline vs TDS + BiLSTM", "",
             f"Subject 89335547, {EPOCHS} epochs, greedy CTC decoding. "
             "Values are mean ± sample std over seeds when n > 1. "
             "Deletions/insertions use corrected columns (repo's DER/IER are swapped).", "",
             "## Main comparison and ablations", "",
             "| Model | Variant | Params | Seeds (n) | val CER | test CER |",
             "|---|---|---|---|---|---|"]
    order = [("Baseline TDS", "default"), ("TDS + BiLSTM", "default"),
             ("TDS + BiLSTM", "hidden 128"), ("TDS + BiLSTM", "unidirectional")]
    for key in order:
        g = groups.get(key)
        if not g:
            continue
        seeds = ", ".join(str(r["seed"]) for r in sorted(g, key=lambda r: r["seed"]))
        lines.append(f"| {key[0]} | {key[1]} | {num_params(*key)} | {seeds} ({len(g)}) | "
                     f"{fmt([r['val']['CER'] for r in g])} | {fmt([r['test']['CER'] for r in g])} |")

    lines += ["", "## Test error breakdown (% of target characters)", "",
              "| Model | Variant | Substitutions | Deletions | Insertions | Total CER |",
              "|---|---|---|---|---|---|"]
    for key in order:
        g = groups.get(key)
        if not g:
            continue
        lines.append(f"| {key[0]} | {key[1]} | {fmt([r['test']['SER'] for r in g])} | "
                     f"{fmt([r['test']['IER'] for r in g])} | {fmt([r['test']['DER'] for r in g])} | "
                     f"{fmt([r['test']['CER'] for r in g])} |")

    lines += ["", "## Per-run results", "",
              "| Model | Variant | Seed | val CER | test CER | train CER (last epoch) | Log dir |",
              "|---|---|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: (order.index((r["model"], r["variant"])), r["seed"])):
        lines.append(f"| {r['model']} | {r['variant']} | {r['seed']} | {r['val']['CER']:.2f} | "
                     f"{r['test']['CER']:.2f} | {r['curve']['train/CER'][-1]:.2f} | `{r['dir']}` |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    write_latex(groups, order)
    plot_curves(groups)


def write_latex(groups, order) -> None:
    """Writes results/hybrid_results.tex: number macros + the two report tables.
    Macros let the report text cite numbers that update when runs are added."""

    def ms(values: list[float]) -> str:
        if len(values) == 1:
            return f"{values[0]:.2f}"
        return f"{np.mean(values):.2f} $\\pm$ {np.std(values, ddof=1):.2f}"

    names = {("Baseline TDS", "default"): "Base", ("TDS + BiLSTM", "default"): "Hyb",
             ("TDS + BiLSTM", "hidden 128"): "HybSmall", ("TDS + BiLSTM", "unidirectional"): "HybUni"}
    rows = {("Baseline TDS", "default"): "TDS (baseline)",
            ("TDS + BiLSTM", "default"): "TDS + BiLSTM",
            ("TDS + BiLSTM", "hidden 128"): "\\quad hidden 128 (param.-matched)",
            ("TDS + BiLSTM", "unidirectional"): "\\quad unidirectional"}
    out = ["% Auto-generated by scripts/summarize_hybrid_runs.py -- do not edit by hand.", ""]
    for key, g in groups.items():
        if key not in names:
            continue
        n = names[key]
        for metric, split, col in (("ValCER", "val", "CER"), ("TestCER", "test", "CER"),
                                   ("TestSub", "test", "SER"), ("TestDel", "test", "IER"),
                                   ("TestIns", "test", "DER")):
            vals = [r[split][col] for r in g]
            out.append(f"\\newcommand{{\\{n}{metric}}}{{{np.mean(vals):.1f}}}")
        out.append(f"\\newcommand{{\\{n}Seeds}}{{{len(g)}}}")
    b, h = groups.get(("Baseline TDS", "default")), groups.get(("TDS + BiLSTM", "default"))
    if b and h:
        bt, ht = np.mean([r["test"]["CER"] for r in b]), np.mean([r["test"]["CER"] for r in h])
        bd, hd = np.mean([r["test"]["IER"] for r in b]), np.mean([r["test"]["IER"] for r in h])
        bs, hs = np.mean([r["test"]["SER"] for r in b]), np.mean([r["test"]["SER"] for r in h])
        out += [f"\\newcommand{{\\HybTestRelGain}}{{{100 * (bt - ht) / bt:.0f}}}",
                f"\\newcommand{{\\HybDelRelGain}}{{{100 * (bd - hd) / bd:.0f}}}",
                f"\\newcommand{{\\HybSubRelGain}}{{{100 * (bs - hs) / bs:.0f}}}"]

    out += ["", "\\newcommand{\\HybridMainTable}{%",
            "\\begin{table}[t]", "\\centering",
            "\\caption{Baseline vs.\\ CNN+RNN hybrid on subject 89335547 (40 epochs, greedy CTC decoding). "
            "CER in \\%, mean $\\pm$ std over seeds; $n$ = number of seeds. "
            "Ablation rows (indented) use a single seed.}",
            "\\label{tab:hybrid-main}", "\\small",
            "\\begin{tabular}{lrcrr}", "\\toprule",
            "Model & Params & $n$ & Val CER $\\downarrow$ & Test CER $\\downarrow$ \\\\", "\\midrule"]
    params = {k: num_params(*k) for k in order}
    for key in order:
        g = groups.get(key)
        if not g:
            continue
        out.append(f"{rows[key]} & {params[key]} & {len(g)} & {ms([r['val']['CER'] for r in g])} & "
                   f"{ms([r['test']['CER'] for r in g])} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}}", ""]

    out += ["\\newcommand{\\HybridErrorTable}{%",
            "\\begin{table}[t]", "\\centering",
            "\\caption{Test error breakdown (\\% of target characters), mean $\\pm$ std over seeds. "
            "Deletions = missed keystrokes; insertions = spurious keystrokes. The emg2qwerty code labels "
            "these two columns the other way round (IER/DER); we verified the correct mapping with constructed examples.}",
            "\\label{tab:hybrid-errors}", "\\small",
            "\\begin{tabular}{lcccc}", "\\toprule",
            "Model & Substitutions & Deletions & Insertions & CER \\\\", "\\midrule"]
    for key in order[:2]:
        g = groups.get(key)
        if not g:
            continue
        out.append(f"{rows[key]} & {ms([r['test']['SER'] for r in g])} & {ms([r['test']['IER'] for r in g])} & "
                   f"{ms([r['test']['DER'] for r in g])} & {ms([r['test']['CER'] for r in g])} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}}", ""]
    (OUT / "hybrid_results.tex").write_text("\n".join(out))
    print(f"wrote {OUT / 'hybrid_results.tex'}")


def plot_curves(groups) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for name, style in (("Baseline TDS", "--"), ("TDS + BiLSTM", "-")):
        g = groups.get((name, "default"), [])
        curves = np.array([r["curve"]["val/CER"][:EPOCHS] for r in g
                           if len(r["curve"].get("val/CER", [])) >= EPOCHS])
        if len(curves) == 0:
            continue
        curves = curves[:, 1:]  # drop epoch 1 (CER >1000% before any training)
        epochs = np.arange(2, EPOCHS + 1)
        mean = curves.mean(0)
        color = COLORS[name]
        ax.plot(epochs, mean, style, color=color, linewidth=2, label=f"{name} (n={len(curves)})")
        if len(curves) > 1:
            std = curves.std(0, ddof=1)
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
        ax.annotate(f"{mean[-1]:.1f}", (epochs[-1], mean[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color="#333333")
    ax.set_ylim(0, 105)
    ax.set_xlim(2, EPOCHS + 3)  # epoch 1 CER is >1000% (untrained); omitted
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation CER (%)")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"val_cer_curves.{ext}", dpi=200)
    print(f"\nwrote {OUT / 'val_cer_curves.png'}")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
