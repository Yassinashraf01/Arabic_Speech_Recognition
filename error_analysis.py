"""Error analysis of saved predictions (run from the repo root, venv active).

    python error_analysis.py

Reads  results_local/fine_tuned  (after)  and  results_local/zero_shot_small  (before),
prints numeric tables, and writes CSVs (UTF-8 with BOM, so Excel shows Arabic correctly)
to results_local/error_analysis/.
"""
import argparse
import os
from collections import Counter

import jiwer
import pandas as pd

import evaluation.report as R
from evaluation.metrics import compute_wer_cer
from preprocessing.text import normalize_arabic


def prepare(df):
    """Add normalized text, loop flag and drop clips whose reference is tag-only/empty."""
    df = df.copy()
    df["ref_n"] = df["ref"].map(normalize_arabic)
    df["hyp_n"] = df["hyp"].map(normalize_arabic)
    df = df[df.ref_n != ""].reset_index(drop=True)
    df["ref_words"] = df.ref_n.str.split().str.len()
    df["hyp_words"] = df.hyp_n.str.split().str.len()
    df["loop"] = df.hyp_words > 3 * df.ref_words + 5
    df["clip_wer"] = [100 * jiwer.wer(r, h) if h else 100.0 for r, h in zip(df.ref_n, df.hyp_n)]
    return df


def wer_with_and_without_loops(df):
    out = {}
    for name, g in df.groupby("dialect"):
        all_wer = compute_wer_cer(g.ref_n.tolist(), g.hyp_n.tolist(), normalize=False)[0]
        k = g[~g.loop]
        out[name] = {"clips": len(g), "loop_clips": int(g.loop.sum()),
                     "WER_all": all_wer,
                     "WER_without_loops": compute_wer_cer(k.ref_n.tolist(), k.hyp_n.tolist(), False)[0]}
    out = pd.DataFrame(out).T
    return out.round(1)


def error_types(df):
    """Substitution / deletion / insertion counts as % of reference words, per dialect."""
    rows = {}
    for name, g in df.groupby("dialect"):
        hyps = [h if h else "<empty>" for h in g.hyp_n]
        wo = jiwer.process_words(g.ref_n.tolist(), hyps)
        n = sum(len(r) for r in wo.references)
        rows[name] = {"substitution_%": 100 * wo.substitutions / n,
                      "deletion_%": 100 * wo.deletions / n,
                      "insertion_%": 100 * wo.insertions / n}
    return pd.DataFrame(rows).T.round(1)


def confusions(df, top=40):
    """Most frequent (reference word -> hypothesis word) substitutions, all dialects."""
    hyps = [h if h else "<empty>" for h in df.hyp_n]
    wo = jiwer.process_words(df.ref_n.tolist(), hyps)
    c = Counter()
    for refw, hypw, chunks in zip(wo.references, wo.hypotheses, wo.alignments):
        for ch in chunks:
            if ch.type == "substitute":
                for k in range(ch.ref_end_idx - ch.ref_start_idx):
                    c[(refw[ch.ref_start_idx + k], hypw[ch.hyp_start_idx + k])] += 1
    return pd.DataFrame([(r, h, n) for (r, h), n in c.most_common(top)],
                        columns=["reference_word", "model_wrote", "count"])


def by_duration(df):
    bins = [0, 3, 6, 10, 1000]
    labels = ["<3 s", "3-6 s", "6-10 s", ">10 s"]
    d = df.assign(length=pd.cut(df.sec, bins=bins, labels=labels))
    rows = {}
    for name, g in d.groupby("length", observed=True):
        rows[str(name)] = {"clips": len(g),
                           "WER": compute_wer_cer(g.ref_n.tolist(), g.hyp_n.tolist(), False)[0],
                           "loop_clips": int(g.loop.sum())}
    return pd.DataFrame(rows).T.round(1)


def dialect_by_gender(df):
    d = df[df.gender.isin(["M", "F"])]
    rows = {}
    for (dia, gen), g in d.groupby(["dialect", "gender"]):
        rows[(dia, gen)] = {"clips": len(g),
                            "WER": compute_wer_cer(g.ref_n.tolist(), g.hyp_n.tolist(), False)[0]}
    t = pd.DataFrame(rows).T.round(1)
    t.index.names = ["dialect", "gender"]
    return t


def example_clips(df, n_each=5, seed=0):
    """Per dialect: n random clips and the n worst non-loop clips (for qualitative analysis)."""
    parts = []
    for name, g in df.groupby("dialect"):
        rnd = g.sample(min(n_each, len(g)), random_state=seed).assign(kind="random")
        worst = g[~g.loop].sort_values("clip_wer", ascending=False).head(n_each).assign(kind="worst")
        loops = g[g.loop].head(2).assign(kind="loop")
        parts += [rnd, worst, loops]
    cols = ["dialect", "kind", "seg_id", "gender", "sec", "clip_wer", "ref", "hyp"]
    return pd.concat(parts)[cols].round(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--after", default="results_local/fine_tuned")
    p.add_argument("--before", default="results_local/zero_shot_small")
    p.add_argument("--splits", default="splits.csv")
    p.add_argument("--out", default="results_local/error_analysis")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)

    after = prepare(R.load_predictions(a.after, a.splits))
    before = prepare(R.load_predictions(a.before, a.splits)) if os.path.isdir(a.before) else None

    def save(df, name, index=True):
        df.to_csv(os.path.join(a.out, name), index=index, encoding="utf-8-sig")

    t = wer_with_and_without_loops(after)
    print("\n1. WER WITH vs WITHOUT looping clips (fine-tuned)\n", t); save(t, "wer_loops_after.csv")
    if before is not None:
        tb = wer_with_and_without_loops(before)
        print("\n1b. Same for the zero-shot baseline\n", tb); save(tb, "wer_loops_before.csv")

    t = error_types(after)
    print("\n2. Error types, % of reference words (fine-tuned)\n", t); save(t, "error_types_after.csv")
    if before is not None:
        tb = error_types(before)
        print("\n2b. Error types (zero-shot)\n", tb); save(tb, "error_types_before.csv")

    t = by_duration(after)
    print("\n3. WER by clip length (fine-tuned)\n", t); save(t, "wer_by_duration_after.csv")

    t = dialect_by_gender(after)
    print("\n4. WER by dialect and gender (fine-tuned)\n", t); save(t, "wer_dialect_gender_after.csv")

    save(confusions(after), "top_substitutions_after.csv", index=False)
    save(example_clips(after), "example_clips_after.csv", index=False)
    print(f"\nArabic examples and word confusions were written to {a.out}/ "
          "(open example_clips_after.csv and top_substitutions_after.csv in Excel).")


if __name__ == "__main__":
    main()
