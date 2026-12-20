"""Evaluate a fine-tuned Whisper checkpoint on the Casablanca test split (laptop version).

Run from the repo root, with the virtual environment active:
    python evaluate_local.py --limit 8          # quick smoke test (8 clips per dialect)
    python evaluate_local.py                    # full run (resumable)

Predictions are saved per dialect, so if the run is interrupted, running it again
skips the dialects that are already finished.
"""
import argparse
import os

import pandas as pd

DIALECTS = ["Algeria", "Egypt", "Jordan", "Mauritania", "Morocco", "Palestine", "UAE", "Yemen"]


def build_comparison(before_df, after_df):
    """Per-dialect before/after table (normalized WER/CER) plus an average row."""
    import evaluation.report as R
    b = R.make_tables(before_df)[0]
    a = R.make_tables(after_df)[0]
    cmp = pd.DataFrame({
        "WER_before": b.WER_norm, "WER_after": a.WER_norm,
        "CER_before": b.CER_norm, "CER_after": a.CER_norm,
        "loops_before": b.possible_loops, "loops_after": a.possible_loops})
    cmp.loc["AVG of dialects"] = cmp.mean()
    cmp["WER_abs_drop"] = cmp.WER_before - cmp.WER_after
    cmp["WER_rel_drop_%"] = 100 * cmp.WER_abs_drop / cmp.WER_before
    return cmp.round(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="model", help="folder with the fine-tuned weights")
    p.add_argument("--processor", default="openai/whisper-small")
    p.add_argument("--out", default="results_local/fine_tuned")
    p.add_argument("--baseline", default="results_local/zero_shot_small",
                   help="folder with the zero-shot prediction CSVs (optional)")
    p.add_argument("--splits", default="splits.csv")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="clips per dialect (smoke test)")
    a = p.parse_args()

    import torch
    from datasets import Audio, load_dataset
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    import evaluation.report as R
    import evaluation.transcribe as T

    if not torch.cuda.is_available():
        raise SystemExit("No GPU detected. Check the PyTorch install before running this.")

    processor = WhisperProcessor.from_pretrained(a.processor)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, dtype=torch.float16)
    model = model.to("cuda").eval()
    print("model loaded on", torch.cuda.get_device_name(0), flush=True)

    os.makedirs(a.out, exist_ok=True)
    for c in DIALECTS:
        path = os.path.join(a.out, f"{c}.csv")
        if os.path.exists(path):
            print("skip (already done):", c, flush=True)
            continue
        ds = load_dataset("UBC-NLP/Casablanca", c, split="test")
        if a.limit:
            ds = ds.select(range(min(a.limit, len(ds))))
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        hyps = T.transcribe(model, processor, ds, batch_size=a.batch_size)
        pd.DataFrame({"dialect": c, "seg_id": ds["seg_id"], "ref": ds["transcription"],
                      "hyp": hyps, "sec": ds["duration"]}).to_csv(path, index=False)
        print("done:", c, len(hyps), flush=True)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    after = R.load_predictions(a.out, a.splits)
    by_dialect, by_gender, overall, macro = R.make_tables(after)
    print("\nFINE-TUNED BY DIALECT\n", by_dialect)
    print("\nFINE-TUNED BY GENDER\n", by_gender)
    print("\nFINE-TUNED OVERALL\n", overall)
    by_dialect.to_csv(os.path.join(a.out + "_by_dialect.csv"))
    by_gender.to_csv(os.path.join(a.out + "_by_gender.csv"))

    if os.path.isdir(a.baseline):
        before = R.load_predictions(a.baseline, a.splits)
        if a.limit:   # compare on the same clips only
            keys = after[["dialect", "seg_id"]]
            before = before.merge(keys, on=["dialect", "seg_id"])
        cmp = build_comparison(before, after)
        print("\nBEFORE vs AFTER (normalized)\n", cmp)
        cmp.to_csv(a.out + "_comparison.csv")
    else:
        print("\n(no baseline folder found at", a.baseline, "- skipping before/after table)")


if __name__ == "__main__":
    main()
