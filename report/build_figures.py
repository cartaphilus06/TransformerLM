"""Rebuild the report's figure PDFs and CSV from the archived text and notebook outputs."""

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
FIGURES = REPORT / "figures"

EXPERIMENTS = ("gpt_v1", "gpt_v2_constant", "gpt_v2_cosine")
LABELS = ("GPT v1", "GPT v2 · constant LR", "GPT v2 · cosine")
EXPERIMENT_COLORS = ("#227385", "#637490", "#9d462d")
TRAIN_COLOR = "#227385"
VAL_COLOR = "#9d462d"
INK = "#172434"
GRID = "#dce3e9"

LOG_PATTERN = re.compile(
    r"^Step\s+(?P<logged_step>\d+)\s+\|\s*"
    r"(?:Phase step:\s+(?P<phase_step>\d+)\s+\|\s*)?"
    r"Train loss:\s+(?P<train_loss>[\d.]+)\s+\|\s*"
    r"Val loss:\s+(?P<validation_loss>[\d.]+)\s+\|\s*"
    r"Val perplexity:\s+(?P<validation_perplexity>[\d.]+)"
    r"(?:\s+\|\s*(?:Learning rate|LR):\s+(?P<learning_rate>[\d.]+))?\s*$",
    re.MULTILINE,
)
TEST_PATTERN = re.compile(
    r"^Evaluating .*?\.\.\.\nTest loss: ([\d.]+)\n"
    r"Test perplexity: ([\d.]+)\nEvaluated tokens: ([\d,]+)",
    re.MULTILINE,
)
COUNT_PATTERN = re.compile(r"^GPT .*?: ([\d,]+) \([\d.]+M\)", re.MULTILINE)
CSV_FIELDS = (
    "record_type", "experiment", "run_id", "step_basis", "record_index", "logged_step",
    "reported_global_step", "phase_step", "checkpoint_step",
    "optimizer_updates", "train_loss", "validation_loss", "validation_perplexity",
    "learning_rate", "test_loss", "test_perplexity", "scored_test_targets",
    "trainable_parameters", "source",
)


def notebook_output(cells, predicate):
    for cell in cells:
        for output in cell.get("outputs", []):
            value = "".join(output.get("text", []))
            if predicate(value):
                return value
    raise ValueError("An expected saved output is missing from transformer.ipynb.")


def read_evidence():
    cells = json.loads((ROOT / "transformer.ipynb").read_text(encoding="utf-8"))["cells"]
    v1_output = notebook_output(cells, lambda value: "Step  2700 |" in value and "Step  7600 |" in value)
    test_output = notebook_output(cells, lambda value: value.count("Test perplexity:") == 3)
    count_output = notebook_output(cells, lambda value: value.count("M)") == 3)
    sources = (
        "transformer.ipynb / saved GPT v1 continuation output",
        "checkpoints_v2/training_log.txt",
        "checkpoints_v2_cosine/training_log.txt",
    )
    source_text = [v1_output]
    source_text.extend((ROOT / source).read_text(encoding="utf-8") for source in sources[1:])
    logs = {}
    for experiment, source, value in zip(EXPERIMENTS, sources, source_text, strict=True):
        records = []
        for index, match in enumerate(LOG_PATTERN.finditer(value), start=1):
            records.append({
                "record_type": "training_log",
                "experiment": experiment,
                "run_id": "v1_notebook_continuation" if experiment == "gpt_v1" else experiment,
                "step_basis": "notebook label" if experiment == "gpt_v1" else "log label",
                "record_index": index,
                "source": source,
                **{field: value for field, value in match.groupdict().items() if value is not None},
            })
        logs[experiment] = records

    # These mappings were verified against the local best checkpoint metadata.
    # The binary checkpoints are intentionally unnecessary for regenerating the report.
    test_outputs = TEST_PATTERN.findall(test_output)
    counts = COUNT_PATTERN.findall(count_output)
    best_records = (
        (7_300, 7_300, 35_897),
        (24_400, 24_401, 24_401),
        (29_401, 29_401, 29_401),
    )
    summary = []
    for experiment, (loss, ppl, targets), count, best in zip(
        EXPERIMENTS, test_outputs, counts, best_records, strict=True
    ):
        logged_step, checkpoint_step, optimizer_updates = best
        selected = next(row for row in logs[experiment] if int(row["logged_step"]) == logged_step)
        summary.append({
            "record_type": "archived_best_summary",
            "experiment": experiment,
            "run_id": selected["run_id"],
            "step_basis": selected["step_basis"],
            "logged_step": logged_step,
            "phase_step": selected.get("phase_step", ""),
            "checkpoint_step": checkpoint_step,
            "optimizer_updates": optimizer_updates,
            "validation_loss": selected["validation_loss"],
            "validation_perplexity": selected["validation_perplexity"],
            "test_loss": loss,
            "test_perplexity": ppl,
            "scored_test_targets": targets.replace(",", ""),
            "trainable_parameters": count.replace(",", ""),
            "source": f"{selected['source']}; best checkpoint metadata; transformer.ipynb / test and parameter outputs",
        })
    return logs, summary


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def loss_curve(records, summary, name, xfield, xlabel, low, high, tick):
    fig, axis = plt.subplots(figsize=(4.5, 2.65), layout="constrained")
    x = [int(row[xfield]) for row in records]
    axis.plot(x, [float(row["train_loss"]) for row in records],
              color=TRAIN_COLOR, label="Train estimate", linewidth=1.35)
    axis.plot(x, [float(row["validation_loss"]) for row in records],
              color=VAL_COLOR, label="Validation estimate", linewidth=1.35)
    best_x = int(summary[xfield])
    axis.scatter(best_x, float(summary["validation_loss"]), s=28, marker="D",
                 facecolor="white", edgecolor=VAL_COLOR, linewidth=1.1, zorder=5,
                 label="Selected checkpoint")
    axis.set(xlabel=xlabel, ylabel="Loss (nats per token)", xlim=(low, high))
    axis.set_axisbelow(True)
    axis.xaxis.set_major_locator(MultipleLocator(tick))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.grid(axis="y")
    axis.legend(loc="best", handlelength=1.5, labelspacing=0.25)
    save(fig, name)


def lr_schedule(records):
    fig, axis = plt.subplots(figsize=(4.5, 2.65), layout="constrained")
    phase = np.linspace(0, 5_000, 501)
    rate = 1e-5 + 0.5 * (1e-4 - 1e-5) * (1 + np.cos(np.pi * phase / 5_000))
    axis.plot(phase, 1e5 * rate, color=TRAIN_COLOR, linewidth=1.45, label="Schedule formula")
    axis.scatter([int(row["phase_step"]) for row in records],
                 [1e5 * float(row["learning_rate"]) for row in records],
                 color=VAL_COLOR, s=12, facecolors="white", linewidths=0.8, zorder=3,
                 label="Logged learning rate")
    axis.set(xlabel="Cosine-phase updates", ylabel=r"Learning rate ($\times 10^{-5}$)", xlim=(-100, 5_100))
    axis.xaxis.set_major_locator(MultipleLocator(1_000))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.grid(axis="y")
    axis.legend(loc="upper right", handlelength=1.5, labelspacing=0.3)
    save(fig, "cosine_learning_rate")


def comparison(rows, field, xlabel, bounds, name, scale=1):
    fig, axis = plt.subplots(figsize=(4.5, 2.22), layout="constrained")
    values = [float(row[field]) / scale for row in rows]
    for index, (value, color) in enumerate(zip(values, EXPERIMENT_COLORS, strict=True)):
        axis.scatter(value, index, s=35, color=color, zorder=3)
        axis.annotate(f"{value:.2f}", (value, index), xytext=(7, 0), textcoords="offset points",
                      ha="left", va="center", color=INK, fontsize=9.2)
    axis.set(xlabel=xlabel, xlim=bounds, ylim=(2.65, -0.65))
    axis.set_yticks(range(len(LABELS)), LABELS)
    axis.grid(axis="x")
    axis.tick_params(axis="y", length=0)
    save(fig, name)


def recovered_v1():
    with (REPORT / "recovered_gpt_v1.csv").open(newline="", encoding="utf-8") as stream:
        return [
            {**row, "record_type": "recovered_observation", "experiment": "gpt_v1",
             "record_index": index}
            for index, row in enumerate(csv.DictReader(stream), start=1)
        ]


def v1_history(notebook_rows, recovered, summary, *, perplexity=False):
    panels = [
        ("v1_run_a", "Historical run A", "Run A step label", "logged_step"),
        ("v1_run_b", "Historical run B (batch 48)", "Run B step label", "logged_step"),
        ("v1_cosine_console", "GPT v1 cosine console observations", "Console step label", "logged_step"),
        ("v1_reported_cosine", "Conversation cosine excerpt", "Reported global label", "reported_global_step"),
        ("v1_notebook_continuation", "Notebook continuation", "Notebook step label", "logged_step"),
    ]
    fig, grid = plt.subplots(2, 3, figsize=(8.4, 3.52), layout="constrained")
    fields = [("validation_perplexity", VAL_COLOR, "Validation perplexity")] if perplexity else [
        ("train_loss", TRAIN_COLOR, "Training loss"),
        ("validation_loss", VAL_COLOR, "Validation loss"),
    ]
    for axis, (run, title, xlabel, step_field) in zip(grid.flat, panels):
        records = [row for row in recovered + notebook_rows if row["run_id"] == run and row.get(step_field)]
        steps = [int(row[step_field]) for row in records]
        for field, color, label in fields:
            axis.scatter(steps, [float(row[field]) for row in records], color=color, s=12, label=label)
        if run == "v1_notebook_continuation":
            field = "validation_perplexity" if perplexity else "validation_loss"
            axis.scatter(int(summary["logged_step"]), float(summary[field]), marker="D", s=32,
                         facecolors="none", edgecolors=VAL_COLOR, zorder=5, label="Archived best")
        axis.set(xlabel=xlabel,
                 ylabel="Validation perplexity" if perplexity else "Loss (nats per token)")
        axis.set_title(title, fontsize=8.1 if run == "v1_cosine_console" else "large")
        if run == "v1_reported_cosine":
            axis.set_xticks(steps)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        axis.grid(axis="y")
        axis.set_axisbelow(True)
        if not perplexity or run == "v1_notebook_continuation":
            axis.legend(loc="best", fontsize=7.8)
    grid.flat[-1].set_axis_off()
    save(fig, "gpt_v1_validation_perplexity" if perplexity else "gpt_v1_losses")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#a5b0ba",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "grid.color": GRID,
        "grid.linewidth": 0.65,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": GRID,
        "legend.fontsize": 8.4,
        "pdf.fonttype": 42,
    })
    logs, summary = read_evidence()
    recovered = recovered_v1()
    with (REPORT / "experimental_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
        for experiment in EXPERIMENTS:
            writer.writerows(logs[experiment])
        writer.writerows(recovered)

    v1, constant, cosine = (logs[experiment] for experiment in EXPERIMENTS)
    v1_history(v1, recovered, summary[0])
    v1_history(v1, recovered, summary[0], perplexity=True)
    loss_curve(constant, summary[1], "gpt_v2_constant_losses", "logged_step", "Logged step",
               -500, 25_700, 5_000)
    loss_curve(cosine, summary[2], "gpt_v2_cosine_losses", "phase_step", "Cosine-phase updates",
               -100, 5_100, 1_000)
    lr_schedule(cosine)
    comparison(summary, "validation_perplexity", "Validation perplexity of test checkpoints",
               (140, 157), "validation_perplexity")
    comparison(summary, "test_perplexity", "Archived test perplexity",
               (151, 170), "test_perplexity")
    comparison(summary, "trainable_parameters", "Trainable parameters (millions)",
               (9, 26), "parameter_counts", scale=1e6)


if __name__ == "__main__":
    main()
