"""Summarize baseline vs TDS+BiLSTM runs into report tables and figures.

Scans logs/*/*/ for single_user runs, reads each run's Hydra overrides and
TensorBoard scalars, and writes to results/:
  - runs.csv                one row per run (final val/test metrics of the best checkpoint)
  - summary.md              main 40-epoch table (mean ± std over seeds), error breakdown,
                            40- and 80-epoch ablations, per-run results
  - hybrid_results.tex      LaTeX number macros + report tables
  - val_cer_curves.{png,pdf}       40 epochs: baseline vs hybrid, mean ± std over seeds
  - ablation80_curves.{png,pdf}    80 epochs: all variants

Two training budgets are kept apart, because the LR schedule (10-epoch warm-up, then
cosine decay to max_epochs) depends on max_epochs:
  - 40 epochs: the shared group protocol (main comparison, 3 seeds)
  - 80 epochs: ablations (single seed), see notes/tds_bilstm_notes.md

Error types follow the emg2qwerty definition (metrics.py calls
editops(prediction, target)): the edits needed to turn the prediction into the
target. Deletion (DER) = remove a spurious predicted character; insertion (IER) =
add a missed character; substitution (SER) = replace a wrong character.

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
MAIN_EPOCHS, LONG_EPOCHS = 40, 80

BASE = ("Baseline TDS", "default")
HYB = ("TDS + BiLSTM", "default")
SMALL = ("TDS + BiLSTM", "hidden 128")
UNI = ("TDS + BiLSTM", "unidirectional")
ORDER = [BASE, HYB, SMALL, UNI]

PARAMS = {BASE: "5.29M", HYB: "8.95M", SMALL: "6.56M", UNI: "6.82M"}
MACRO = {BASE: "Base", HYB: "Hyb", SMALL: "HybSmall", UNI: "HybUni"}
TEX_ROW = {BASE: "TDS (baseline)", HYB: "TDS + BiLSTM (256/dir.)",
           SMALL: "TDS + BiLSTM, 128/dir.", UNI: "TDS + LSTM, forward-only"}

# Light-mode categorical palette, slots in fixed order (blue, orange, aqua, yellow).
COLORS = {BASE: "#257de0", HYB: "#f47230", SMALL: "#00b894", UNI: "#f2a600"}
STYLES = {BASE: "--", HYB: "-", SMALL: "-.", UNI: ":"}
# Short names for figure legends (figures are shown at half page width).
FIG_LABEL = {BASE: "Baseline TDS", HYB: "BiLSTM 256", SMALL: "BiLSTM 128", UNI: "Forward-only LSTM"}


def parse_overrides(run_dir: Path) -> dict[str, str]:
    path = run_dir / "hydra_configs" / "overrides.yaml"
    if not path.exists():
        return {}
    return dict(o.split("=", 1) for o in (yaml.safe_load(path.read_text()) or []))


def label_run(ov: dict[str, str]) -> tuple[tuple[str, str], int] | None:
    """Returns ((model, variant), epochs) or None if the run is not part of the study."""
    if ov.get("user") != "single_user":
        return None
    try:
        epochs = int(ov.get("trainer.max_epochs", -1))
    except ValueError:
        return None
    if epochs not in (MAIN_EPOCHS, LONG_EPOCHS):
        return None
    if any(k.startswith(("optimizer.", "lr_scheduler.", "datamodule.", "transforms")) for k in ov):
        return None  # other experiments (e.g. teammates' directions); not in these tables
    if ov.get("model", "tds_conv_ctc") == "tds_conv_ctc":
        return (None if any(k.startswith("module.") for k in ov) else (BASE, epochs))
    if ov["model"] == "tds_bilstm_ctc":
        module_ov = {k: v for k, v in ov.items() if k.startswith("module.")}
        if module_ov == {"module.lstm_hidden_size": "128"}:
            return SMALL, epochs
        if module_ov == {"module.bidirectional": "false"}:
            return UNI, epochs
        if not module_ov:
            return HYB, epochs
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


def escape_epoch(run: dict) -> int | None:
    """First epoch (1-indexed) with val CER < 99%, i.e. the model stops predicting only blanks."""
    for i, v in enumerate(run["curve"].get("val/CER", [])):
        if i > 0 and v < 99.0:
            return i + 1
    return None


def mean(values):
    return float(np.mean(values))


def fmt(values: list[float], pm: str = "±") -> str:
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{np.mean(values):.2f} {pm} {np.std(values, ddof=1):.2f}"


def fmt_escape(runs: list[dict]) -> str:
    eps = [escape_epoch(r) for r in runs]
    return ", ".join("never" if e is None else str(e) for e in eps)


def collect() -> list[dict]:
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
        runs.append({"key": label[0], "epochs": label[1],
                     "seed": int(ov.get("seed", DEFAULT_SEED)),
                     "dir": str(run_dir.relative_to(ROOT)), **s})
    return runs


def write_csv(runs: list[dict]) -> None:
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "variant", "epochs", "seed", "val_CER", "test_CER", "test_sub",
                    "test_del", "test_ins", "train_CER_last", "escape_epoch", "log_dir"])
        for r in runs:
            v, t = r["val"], r["test"]
            w.writerow([*r["key"], r["epochs"], r["seed"], f"{v['CER']:.3f}", f"{t['CER']:.3f}",
                        f"{t['SER']:.3f}", f"{t['DER']:.3f}", f"{t['IER']:.3f}",
                        f"{r['curve']['train/CER'][-1]:.3f}", escape_epoch(r) or "", r["dir"]])


def write_markdown(g40: dict, g80: dict, runs: list[dict]) -> None:
    L = ["# Results: baseline vs TDS + BiLSTM", "",
         "Subject 89335547, greedy CTC decoding. Values are mean ± sample std over seeds when n > 1. "
         "Error types are edits that turn the prediction into the target (emg2qwerty definition): "
         "deletion = spurious character removed, insertion = missed character added. "
         "\"Starts learning\" = first epoch with val CER < 99% (before that the model outputs only blanks).", "",
         f"## Main comparison ({MAIN_EPOCHS} epochs)", "",
         "| Model | Params | Seeds (n) | val CER | test CER | Starts learning (epoch) |",
         "|---|---|---|---|---|---|"]
    for key in (BASE, HYB):
        g = g40.get(key)
        if g:
            seeds = ", ".join(str(r["seed"]) for r in sorted(g, key=lambda r: r["seed"]))
            L.append(f"| {TEX_ROW[key]} | {PARAMS[key]} | {seeds} ({len(g)}) | "
                     f"{fmt([r['val']['CER'] for r in g])} | {fmt([r['test']['CER'] for r in g])} | {fmt_escape(g)} |")

    L += ["", f"## Test error breakdown ({MAIN_EPOCHS} epochs, % of target characters)", "",
          "| Model | Substitutions | Deletions | Insertions | Total CER |", "|---|---|---|---|---|"]
    for key in (BASE, HYB):
        g = g40.get(key)
        if g:
            L.append(f"| {TEX_ROW[key]} | {fmt([r['test']['SER'] for r in g])} | {fmt([r['test']['DER'] for r in g])} | "
                     f"{fmt([r['test']['IER'] for r in g])} | {fmt([r['test']['CER'] for r in g])} |")

    for title, groups, ep in (("Ablations at 40 epochs (optimization-limited, see notes)", g40, MAIN_EPOCHS),
                              ("Ablations at 80 epochs", g80, LONG_EPOCHS)):
        rows = [k for k in ORDER if groups.get(k) and (ep == LONG_EPOCHS or k in (SMALL, UNI))]
        if not rows:
            continue
        L += ["", f"## {title}", "",
              "| Model | Params | n | val CER | test CER | Subs | Dels | Ins | Starts learning (epoch) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for key in rows:
            g = groups[key]
            L.append(f"| {TEX_ROW[key]} | {PARAMS[key]} | {len(g)} | {fmt([r['val']['CER'] for r in g])} | "
                     f"{fmt([r['test']['CER'] for r in g])} | {fmt([r['test']['SER'] for r in g])} | "
                     f"{fmt([r['test']['DER'] for r in g])} | {fmt([r['test']['IER'] for r in g])} | {fmt_escape(g)} |")

    L += ["", "## Per-run results", "",
          "| Model | Epochs | Seed | val CER | test CER | train CER (last epoch) | Starts learning | Log dir |",
          "|---|---|---|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: (r["epochs"], ORDER.index(r["key"]), r["seed"])):
        e = escape_epoch(r)
        L.append(f"| {TEX_ROW[r['key']]} | {r['epochs']} | {r['seed']} | {r['val']['CER']:.2f} | "
                 f"{r['test']['CER']:.2f} | {r['curve']['train/CER'][-1]:.2f} | {e or 'never'} | `{r['dir']}` |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def write_latex(g40: dict, g80: dict) -> None:
    """Number macros (so report text updates with the runs) and the report tables."""

    def ms(values):
        return fmt(values, pm="$\\pm$")

    def esc(runs):
        return fmt_escape(runs).replace("never", "never ($>$" + str(len(runs[0]["curve"]["val/CER"])) + ")")

    out = ["% Auto-generated by scripts/summarize_hybrid_runs.py -- do not edit by hand.", ""]
    for prefix, groups in (("", g40), ("Long", g80)):
        for key, g in groups.items():
            n = prefix + MACRO[key]
            for metric, split, col in (("ValCER", "val", "CER"), ("TestCER", "test", "CER"),
                                       ("TestSub", "test", "SER"), ("TestDel", "test", "DER"),
                                       ("TestIns", "test", "IER")):
                out.append(f"\\newcommand{{\\{n}{metric}}}{{{mean([r[split][col] for r in g]):.1f}}}")
            out.append(f"\\newcommand{{\\{n}Seeds}}{{{len(g)}}}")
            out.append(f"\\newcommand{{\\{n}Escape}}{{{fmt_escape(g)}}}")
            out.append(f"\\newcommand{{\\{n}TrainCER}}{{{mean([r['curve']['train/CER'][-1] for r in g]):.1f}}}")
    b, h = g40.get(BASE), g40.get(HYB)
    if b and h:
        def rel(col):
            bv, hv = mean([r["test"][col] for r in b]), mean([r["test"][col] for r in h])
            return f"{100 * (bv - hv) / bv:.0f}"
        out += [f"\\newcommand{{\\HybTestRelGain}}{{{rel('CER')}}}",
                f"\\newcommand{{\\HybInsRelGain}}{{{rel('IER')}}}",
                f"\\newcommand{{\\HybSubRelGain}}{{{rel('SER')}}}"]

    out += ["", "\\newcommand{\\HybridMainTable}{%", "\\begin{table}[t]", "\\centering",
            f"\\caption{{Baseline vs.\\ CNN+RNN hybrid on subject 89335547 ({MAIN_EPOCHS} epochs, greedy CTC decoding). "
            "CER in \\%, mean $\\pm$ std over $n$ seeds. ``Starts learning'' is the first epoch with "
            "validation CER below 99\\%, i.e.\\ when the model stops predicting only blanks (one value per seed).}",
            "\\label{tab:hybrid-main}", "\\small", "\\begin{tabular}{lrcccc}", "\\toprule",
            "Model & Params & $n$ & Val CER $\\downarrow$ & Test CER $\\downarrow$ & Starts learning \\\\", "\\midrule"]
    for key in (BASE, HYB):
        g = g40.get(key)
        if g:
            out.append(f"{TEX_ROW[key]} & {PARAMS[key]} & {len(g)} & {ms([r['val']['CER'] for r in g])} & "
                       f"{ms([r['test']['CER'] for r in g])} & {esc(g)} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}}", ""]

    out += ["\\newcommand{\\HybridErrorTable}{%", "\\begin{table}[t]", "\\centering",
            f"\\caption{{Test error breakdown ({MAIN_EPOCHS} epochs; \\% of target characters), mean $\\pm$ std over seeds. "
            "Error types count the edits that turn the prediction into the reference (emg2qwerty definition): "
            "a deletion removes a spurious character, an insertion adds a missed one.}",
            "\\label{tab:hybrid-errors}", "\\small", "\\begin{tabular}{lcccc}", "\\toprule",
            "Model & Substitutions & Deletions & Insertions & CER \\\\", "\\midrule"]
    for key in (BASE, HYB):
        g = g40.get(key)
        if g:
            out.append(f"{TEX_ROW[key]} & {ms([r['test']['SER'] for r in g])} & {ms([r['test']['DER'] for r in g])} & "
                       f"{ms([r['test']['IER'] for r in g])} & {ms([r['test']['CER'] for r in g])} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}}", ""]

    out += ["\\newcommand{\\HybridAblationTable}{%", "\\begin{table}[t]", "\\centering",
            "\\caption{Ablations (single seed, CER in \\%). Left: the shared 40-epoch budget; right: an 80-epoch budget "
            "(all models retrained, since the learning-rate schedule depends on the budget). "
            "``Start'' = first epoch with validation CER below 99\\%.}",
            "\\label{tab:hybrid-ablation}", "\\small", "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{tabular}{lr|ccc|ccc}", "\\toprule",
            " & & \\multicolumn{3}{c|}{40 epochs} & \\multicolumn{3}{c}{80 epochs} \\\\",
            "Model & Params & Start & Val & Test & Start & Val & Test \\\\", "\\midrule"]
    for key in ORDER:
        a = [r for r in g40.get(key, []) if r["seed"] == DEFAULT_SEED]
        c = g80.get(key, [])
        if not a and not c:
            continue
        left = f"{esc(a)} & {a[0]['val']['CER']:.1f} & {a[0]['test']['CER']:.1f}" if a else "-- & -- & --"
        right = f"{esc(c)} & {c[0]['val']['CER']:.1f} & {c[0]['test']['CER']:.1f}" if c else "-- & -- & --"
        out.append(f"{TEX_ROW[key]} & {PARAMS[key]} & {left} & {right} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}}", ""]

    (OUT / "hybrid_results.tex").write_text("\n".join(out))
    print(f"wrote {OUT / 'hybrid_results.tex'}")


def plot(groups: dict, keys: list, epochs_total: int, fname: str, figsize=(5.5, 3.2)) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=figsize)
    drawn = 0
    end_labels = []
    for key in keys:
        g = groups.get(key, [])
        curves = np.array([r["curve"]["val/CER"][:epochs_total] for r in g
                           if len(r["curve"].get("val/CER", [])) >= epochs_total])
        if len(curves) == 0:
            continue
        curves = curves[:, 1:]  # drop epoch 1 (CER >100% before any learning)
        epochs = np.arange(2, epochs_total + 1)
        m = curves.mean(0)
        label = FIG_LABEL[key] + (f" (n={len(curves)})" if len(curves) > 1 else "")
        ax.plot(epochs, m, STYLES[key], color=COLORS[key], linewidth=2, label=label)
        if len(curves) > 1:
            s = curves.std(0, ddof=1)
            ax.fill_between(epochs, m - s, m + s, color=COLORS[key], alpha=0.18, linewidth=0)
        end_labels.append([m[-1], m[-1]])  # [label y, true y]
        drawn += 1
    if drawn == 0:
        plt.close(fig)
        return
    # End-of-line value labels, nudged apart so close values don't overlap.
    end_labels.sort(key=lambda p: p[1])
    for i in range(1, len(end_labels)):
        end_labels[i][0] = max(end_labels[i][0], end_labels[i - 1][0] + 7.5)
    for label_y, true_y in end_labels:
        ax.annotate(f"{true_y:.1f}", (epochs_total, label_y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color="#333333")
    ax.set_ylim(0, 105)
    ax.set_xlim(2, epochs_total * 1.08)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation CER (%)")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              ncol=2, fontsize=7, handlelength=2.2, columnspacing=1.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{fname}.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / fname}.png")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    runs = collect()
    write_csv(runs)
    g40, g80 = defaultdict(list), defaultdict(list)
    for r in runs:
        (g40 if r["epochs"] == MAIN_EPOCHS else g80)[r["key"]].append(r)
    write_markdown(g40, g80, runs)
    write_latex(g40, g80)
    plot(g40, [BASE, HYB], MAIN_EPOCHS, "val_cer_curves", figsize=(3.6, 3.0))
    plot(g80, ORDER, LONG_EPOCHS, "ablation80_curves", figsize=(3.6, 3.0))


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
