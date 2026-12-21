"""results/*.csv -> results/report.md + figures, and the results table inside README.md.

Every number in the report is read from a CSV, so `songmidi report` can rebuild it at any time.
"""

from __future__ import annotations

import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

METRICS = {"note_p": "Precision", "note_r": "Recall", "note_f1": "Note F1",
           "note_offset_f1": "+ offset", "note_offset_velocity_f1": "+ offset + velocity",
           "frame_f1": "Frame F1"}
TESTSETS = {"maestro": "MAESTRO test (concert grand pianos)",
            "robust": "Robust test (other pianos, rooms, noise)"}
# model -> (label, who trained it)
MODELS = {
    "hft_pretrained": ("hFT-Transformer (pretrained)", "existing"),
    "hft_finetuned": ("hFT-Transformer, fine-tuned", "finetuned"),
    "own_crnn_v2": ("Own CRNN v2, from scratch", "own"),
    "own_crnn": ("Own CRNN v1, from scratch", "own"),
    "own_crnn_short": ("Own CRNN, short first run", "own"),
    "basic_pitch": ("Basic Pitch", "existing"),
}
KINDS = {"existing": ("Existing model", "#9c9c9c"), "finetuned": ("Fine-tuned here", "#f47230"),
         "own": ("Trained from scratch here", "#257de0")}
HANDS = {"middle_c": "Split at middle C", "rules": "Hand-written rules",
         "hands_gru": "Learned model (GRU)"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def num(x: str) -> str:
    """Three decimals, halves rounded up (0.7935 -> 0.794)."""
    return str(Decimal(x).quantize(Decimal("0.001"), ROUND_HALF_UP))


def scores(results: Path, testset: str) -> list[dict[str, str]]:
    rows = [r for r in read(results / "own_model.csv") if r["testset"] == testset]
    return sorted(rows, key=lambda r: -float(r["note_f1"]))


def summary_table(results: Path) -> str:
    """Note F1 of every model on both test sets (the README table)."""
    by = {t: {r["model"]: num(r["note_f1"]) for r in scores(results, t)} for t in TESTSETS}
    return table(["Model", "MAESTRO note F1", "Other pianos note F1"],
                 [[label, by["maestro"].get(m, "–"), by["robust"].get(m, "–")]
                  for m, (label, _) in MODELS.items() if m in by["maestro"]])


def score_table(results: Path, testset: str) -> str:
    return table(["Model", *METRICS.values()],
                 [[MODELS[r["model"]][0], *(num(r[m]) for m in METRICS)]
                  for r in scores(results, testset)])


def finetune_table(results: Path) -> str:
    rows = {(r["testset"], r["model"]): r for r in read(results / "finetune.csv")}
    out = []
    for t, label in (("robust", "Other pianos"), ("maestro", "MAESTRO")):
        a, b = rows[t, "hft_pretrained"], rows[t, "hft_finetuned"]
        out += [[label, METRICS[m], num(a[m]), num(b[m]),
                 f"{Decimal(num(b[m])) - Decimal(num(a[m])):+}"]
                for m in ("note_f1", "note_offset_f1", "note_offset_velocity_f1", "frame_f1")]
    return table(["Test set", "Metric", "Before", "After", "Change"], out)


def hands_table(results: Path) -> str:
    rows = {(r["split"], r["method"]): r for r in read(results / "hands.csv")}
    return table(["Method", "Validation", "Test"],
                 [[label, num(rows["valid", k]["accuracy"]), num(rows["test", k]["accuracy"])]
                  for k, label in HANDS.items()])


def _axes(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _figures(results: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)

    def bars(ax, labels: list[str], values: list[float], colors: list[str]) -> None:
        y = range(len(values))
        ax.barh(y, values, height=0.5, color=colors)
        for i, v in zip(y, values, strict=True):
            ax.text(v + 0.012, i, num(str(v)), va="center", fontsize=9, color=INK)
        ax.set_yticks(list(y), labels, color=INK)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])

    sets = {t: scores(results, t) for t in TESTSETS}
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), layout="constrained",
                             height_ratios=[len(v) for v in sets.values()])
    for ax, (t, rows) in zip(axes, sets.items(), strict=True):
        bars(ax, [MODELS[r["model"]][0] for r in rows], [float(r["note_f1"]) for r in rows],
             [KINDS[MODELS[r["model"]][1]][1] for r in rows])
        _axes(ax, f"{TESTSETS[t]}: note F1, higher is better")
    fig.legend(handles=[Patch(color=c, label=k) for k, c in KINDS.values()], ncols=3,
               loc="outside lower center", frameon=False, fontsize=9, labelcolor=INK)
    fig.savefig(out / "note_f1.png", dpi=160, facecolor="white")
    plt.close(fig)

    rows = {r["model"]: r for r in read(results / "finetune.csv") if r["testset"] == "robust"}
    keys = ["note_f1", "note_offset_f1", "note_offset_velocity_f1", "frame_f1"]
    fig, ax = plt.subplots(figsize=(8, 2.9), layout="constrained")
    for i, m in enumerate(keys):
        a, b = float(rows["hft_pretrained"][m]), float(rows["hft_finetuned"][m])
        ax.plot([a, b], [i, i], color=GRID, linewidth=3, zorder=1)
        for v, kind, side in ((a, "existing", "right"), (b, "finetuned", "left")):
            ax.scatter(v, i, s=70, color=KINDS[kind][1], edgecolor="white", linewidth=1.5,
                       zorder=2, label=("Before" if kind == "existing" else "After fine-tuning")
                       if i == 0 else None)
            ax.text(v + (0.013 if side == "left" else -0.013), i, num(str(v)), va="center",
                    ha=side, fontsize=9, color=INK)
    ax.set_yticks(range(len(keys)), [METRICS[m] for m in keys], color=INK)
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.set_xlim(0.35, 1.02)
    _axes(ax, "Fine-tuning hFT-Transformer: scores on other pianos")
    fig.legend(ncols=2, loc="outside lower center", frameon=False, fontsize=9, labelcolor=INK)
    fig.savefig(out / "finetuning.png", dpi=160, facecolor="white")
    plt.close(fig)

    acc = {r["method"]: float(r["accuracy"]) for r in read(results / "hands.csv")
           if r["split"] == "test"}
    fig, ax = plt.subplots(figsize=(8, 1.9), layout="constrained")
    bars(ax, list(HANDS.values()), [acc[k] for k in HANDS],
         [KINDS["own" if k == "hands_gru" else "existing"][1] for k in HANDS])
    _axes(ax, "Left/right hand split: accuracy on the test set")
    fig.savefig(out / "hands.png", dpi=160, facecolor="white")
    plt.close(fig)


def build(results: Path = Path("results"), readme: Path | None = Path("README.md")) -> Path:
    """Write the report and figures; refresh the README table between its two markers."""
    best = {t: {r["model"]: float(r["note_f1"]) for r in scores(results, t)} for t in TESTSETS}
    v2, ft = "own_crnn_v2", "hft_finetuned"
    pieces = {r["pieces"] for r in read(results / "own_model.csv")}
    if len(pieces) != 1:
        raise ValueError(f"models were scored on different numbers of pieces: {sorted(pieces)}")
    hands_test = [r for r in read(results / "hands.csv") if r["split"] == "test"][0]
    timing = read(results / "timing.csv")
    songs = read(results / "songs.csv")
    _figures(results)
    text = f"""# Benchmark report

Generated by `songmidi report` from the CSV files in this folder. Do not edit it by hand.

## In short

- **Fine-tuned hFT-Transformer** (the app's default): note F1 {best['maestro'][ft]:.3f} on MAESTRO and {best['robust'][ft]:.3f} on other pianos, against {best['maestro']['hft_pretrained']:.3f} and {best['robust']['hft_pretrained']:.3f} before fine-tuning.
- **Own CRNN v2**, trained from scratch: {best['maestro'][v2]:.3f} on MAESTRO and {best['robust'][v2]:.3f} on other pianos. Basic Pitch scores {best['maestro']['basic_pitch']:.3f} on MAESTRO.

## How the scores work

- Each model transcribes the same {pieces.pop()} pieces per test set, spread over the MAESTRO v3 test split. Scores are means over pieces, computed with [mir_eval](https://github.com/mir-evaluation/mir_eval).
- **Note F1:** pitch is right and the start is within 50 ms. **+ offset:** the end must also be right (within 50 ms or 20% of the note's length). **+ velocity:** the loudness too.
- The robust test renders the same kind of pieces through two pianos never used in training, then adds room echo, EQ, noise and MP3 compression. It is synthetic, not real recordings.
- With this few pieces, differences of about 0.01 or less should not be read as a win.

## Transcription models

![Note F1 of every model on both test sets](figures/note_f1.png)

### {TESTSETS['maestro']}

{score_table(results, 'maestro')}

### {TESTSETS['robust']}

{score_table(results, 'robust')}

Basic Pitch and the short first run were not scored on the robust test.

## Fine-tuning: before and after

![Scores on other pianos before and after fine-tuning](figures/finetuning.png)

{finetune_table(results)}

## Left/right hand split

![Hand split accuracy of three methods](figures/hands.png)

{hands_table(results)}

Share of notes given to the correct hand, on {int(hands_test['notes']):,} notes from {hands_test['performances']} test performances. The label is the staff a note is written on, which is a close stand-in for the hand that plays it.

## Speed

{table(["Song", "Length", "Model", "Separate", "Transcribe", "Beats", "Total", "Peak GPU memory"],
       [[r["song"], f"{r['minutes']} min", r["model"], f"{r['separate_s']} s",
         f"{r['transcribe_s']} s", f"{r['beats_s']} s", f"{r['total_s']} s",
         f"{r['vram_gb']} GB"] for r in timing])}

Measured on a laptop with an RTX 4050 (6 GB), limited to 4 CPU threads and half the GPU memory.

## Real songs, judged by ear

{table(["Song", "Recognisable?", "Playable?", "Notes"],
       [[r["song"], r["recognisable"] or "not rated", r["playable"] or "not rated", r["notes"]]
        for r in songs])}

{len(songs)} of 5 planned songs listened to so far. Add rows to `results/songs.csv` to extend this table.

## Not measured

- The full 177-piece MAESTRO test split and scores by pitch range.
- The separate effect of each change between own CRNN v1 and v2.
- Accuracy on real band songs, which have no correct answer to compare with.

More detail on each trained model: [hft_finetuned](model_cards/hft_finetuned.md), [own_crnn_v2](model_cards/own_crnn_v2.md), [own_crnn](model_cards/own_crnn.md), [hands_gru](model_cards/hands_gru.md).
"""  # noqa: E501
    report = results / "report.md"
    report.write_text(text, encoding="utf-8", newline="\n")
    if readme and readme.exists():
        old = readme.read_bytes().decode("utf-8")
        if old.count(START) != 1 or old.count(END) != 1:
            raise ValueError(f"{readme} needs one {START} and one {END} marker")
        head, rest = old.split(START)
        tail = rest.split(END)[1]
        new = f"{head}{START}\n{summary_table(results)}\n{END}{tail}"
        readme.write_bytes(new.encode("utf-8"))
    return report
