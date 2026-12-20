"""Turn results.json into RESULTS.md and figures: python -m mlmd_asr.report --release release"""
import argparse
import collections
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .metrics import wer

INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
NAMES = {"MGB3": "MGB-3 (Egyptian)", "MGB5": "MGB-5 (Moroccan)", "CV-ar": "Common Voice (MSA)", "SADA": "SADA (Saudi)",
         "Casablanca": "Casablanca (dialects)", "Mixat-CS": "Mixat (Emirati-English)",
         "Egy-CS": "Egyptian-English", "Libri-clean": "LibriSpeech clean", "Libri-other": "LibriSpeech other",
         "CV-fr": "Common Voice French"}


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def barh(items, title, path, paper=None):
    """Horizontal WER bars, sorted; an orange diamond marks the paper's value where it exists."""
    items = sorted(items, key=lambda kv: -kv[1])
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(items) + 1.5), dpi=160)
    ax.barh([k for k, _ in items], [v for _, v in items], height=0.6, color=BLUE, label="This project")
    for i, (k, v) in enumerate(items):
        ax.text(v + 1, i, f"{v:.1f}", va="center", color=INK, fontsize=9)
    marks = [(i, paper[k]) for i, (k, _) in enumerate(items) if paper and paper.get(k)]
    if marks:
        ax.scatter([v for _, v in marks], [i for i, _ in marks], marker="D", s=55, color=ORANGE, edgecolor="white",
                   linewidth=1.5, zorder=3, label="Paper (about 1,000 h of speech)")
        ax.legend(frameon=False, loc="upper left",
                  bbox_to_anchor=(0, -0.6 / (0.42 * len(items) + 1.0)), ncol=2, labelcolor=MUTED, fontsize=9)
    ax.set_xlim(0, max(v for _, v in items) * 1.12)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style(ax)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("Word error rate (%), lower is better", color=MUTED, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def curves(history, path):
    """Two separate panels, because loss and WER have different units."""
    x = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=160)
    axes[0].plot(x, [h["train_loss"] for h in history], color=BLUE, linewidth=2, label="Train (augmented)")
    axes[0].plot(x, [h["dev_loss"] for h in history], color=ORANGE, linewidth=2, label="Development")
    axes[0].legend(frameon=False, labelcolor=MUTED, fontsize=9)
    axes[0].set_title("Joint CTC + cross-entropy loss", loc="left", color=INK, fontsize=11)
    axes[1].plot(x, [h["wer_mean"] for h in history], color=BLUE, linewidth=2)
    axes[1].set_title("Mean development WER (%), greedy CTC", loc="left", color=INK, fontsize=11)
    for ax in axes:
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_xlabel("Epoch", color=MUTED, fontsize=9)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def same_sample_wer(path, whisper):
    """Our WER on exactly the clips Whisper was scored on (same selection rule as whisper_baseline.py)."""
    if not os.path.exists(path):
        return {}
    sets = collections.defaultdict(list)
    with open(path, encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            sets[row["corpus"]].append(row)
    out = {}
    for corpus, rows in sets.items():
        n = whisper.get(corpus, {}).get("utterances")
        if n and corpus != "MGB3":          # MGB-3 uses four references, which the file does not hold
            pick = rows[::max(len(rows) // n, 1)][:n]
            out[corpus] = wer([r["ref"] for r in pick], [r["hyp"] for r in pick])
    return out


def fmt(v):
    return "–" if v is None else f"{v:.1f}"


def write_markdown(rep, whisper, path, sample=None):
    info, res = rep["info"], rep["results"]
    lines = ["# Results", "",
             f"- Parameters: {info['parameters'] / 1e6:.1f} M",
             f"- Training speech: {info['train_hours']:.1f} h ({info['utterances']:,} utterances)",
             f"- Tokens: {info['vocab']} {info['tokens'].upper()}, character space: {info['char_space']}",
             f"- Decoding weights, tuned on dev only: {rep['decoding']}", "",
             "Training hours by corpus (MGB-5 counts each of its annotators separately): "
             + ", ".join(f"{k} {v:.1f}" for k, v in rep["data"]["train_hours"].items()), "",
             "## Test sets", "",
             "| Test set | Hours | WER | CER | WER after spelling normalisation | TW | Paper WER |",
             "|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        o = r["overall"]
        lines.append(f"| {NAMES.get(k, k)} | {o['hours']:.1f} | {o['WER']:.1f} | {o['CER']:.1f} | {o['WER_ortho']:.1f} | "
                     f"{fmt(o.get('TW'))} | {fmt(o.get('paper_WER'))} |")
    lines += ["", "Notes: for MGB-3, WER is the average over its four annotators. Paper numbers come from its large "
              "model (about 1,000 h). LibriSpeech and French rows here use up to 1,500 clips, not the full test sets. "
              "The French row uses Common Voice 17, not the paper's version.", ""]
    if rep["data"].get("failed"):
        lines += ["Not evaluated because the download failed: " + ", ".join(rep["data"]["failed"]) + ".", ""]
    if sample:
        lines += ["## Zero-shot Whisper-small on the same clips", "",
                  "A pretrained outside reference, not fine-tuned. WER above 100% means it inserted many extra words. "
                  "Our model was trained on the same corpora as most of these sets; Casablanca, Mixat and "
                  "Egyptian-English are corpora it never saw in training.", "",
                  "| Test set | Clips | This model | Whisper-small |", "|---|---|---|---|"]
        lines += [f"| {NAMES.get(k, k)} | {whisper[k]['utterances']} | {v:.1f} | {whisper[k]['WER']:.1f} |" for k, v in sample.items()]
        lines.append("")
    for key, title in (("dialect", "By dialect"), ("gender", "By speaker gender"), ("age", "By speaker age")):
        tables = [(k, r[key]) for k, r in res.items() if key in r]
        if tables:
            lines += [f"## {title}", "", "| Test set | Group | WER | CER | Utterances |", "|---|---|---|---|---|"]
            for k, t in tables:
                for g, v in sorted(t.items(), key=lambda kv: kv[1]["WER"]):
                    g = {"m": "male", "f": "female", "u": "unknown"}.get(g, g) if key == "gender" else g
                    lines.append(f"| {NAMES.get(k, k)} | {g} | {v['WER']:.1f} | {v['CER']:.1f} | {v['utterances']} |")
            lines.append("")
    lines += ["## Code-switching", "", "| Test set | WER | TW | Mean CMI | English words recognised in Latin script |",
              "|---|---|---|---|---|"]
    for k, r in res.items():
        o = r["overall"]
        if "TW" in o:
            lines.append(f"| {NAMES.get(k, k)} | {o['WER']:.1f} | {o['TW']:.1f} | {o['CMI']:.1f} | {o['latin_word_recall']:.1f}% |")
    lines += ["", "## Error analysis", "", "| Test set | Sub | Del | Ins | Main causes of substitutions |", "|---|---|---|---|---|"]
    for k, r in res.items():
        e = r["errors"]
        causes = "; ".join(f"{n} {v}%" for n, v in list(e["substitution_causes"].items())[:3])
        lines.append(f"| {NAMES.get(k, k)} | {e['substitution_rate']:.1f} | {e['deletion_rate']:.1f} | {e['insertion_rate']:.1f} | {causes} |")
    lines += ["", "Most frequent substitutions (reference → output):", ""]
    for k, r in res.items():
        top = ", ".join(f"{a} → {b} ({c})" for a, b, c in r["errors"]["top_substitutions"][:6])
        lines.append(f"- **{NAMES.get(k, k)}:** {top}")
    with open(path, "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    d = ap.parse_args().release

    def read(name, default):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            return default
        with open(p, encoding="utf8") as f:
            return json.load(f)
    rep, history = read("results.json", None), read("history.json", [])
    whisper = read("whisper_baseline.json", {"results": {}})["results"]
    write_markdown(rep, whisper, os.path.join(d, "RESULTS.md"), same_sample_wer(os.path.join(d, "hypotheses.jsonl"), whisper))
    overall = {NAMES.get(k, k): r["overall"] for k, r in rep["results"].items()}
    barh([(k, o["WER"]) for k, o in overall.items()], "Word error rate by test set", os.path.join(d, "wer_by_test_set.png"),
         {k: o.get("paper_WER") for k, o in overall.items()})
    casa = rep["results"].get("Casablanca", {}).get("dialect")
    if casa:
        barh([(k, v["WER"]) for k, v in casa.items()], "Casablanca: word error rate by country", os.path.join(d, "wer_by_dialect.png"))
    if len(history) > 1:
        curves(history, os.path.join(d, "training_curves.png"))


if __name__ == "__main__":
    main()
