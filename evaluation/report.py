"""Score saved predictions: per-dialect and per-gender WER/CER tables."""
import glob

import pandas as pd

from evaluation.metrics import compute_wer_cer
from preprocessing.text import normalize_arabic


def load_predictions(pred_dir, splits_csv):
    files = sorted(glob.glob(f"{pred_dir}/*.csv"))
    df = pd.concat([pd.read_csv(f, dtype={"seg_id": str}) for f in files], ignore_index=True)
    df["ref"] = df["ref"].fillna("").astype(str)
    df["hyp"] = df["hyp"].fillna("").astype(str)
    sp = pd.read_csv(splits_csv, dtype={"seg_id": str})[["dialect", "seg_id", "gender"]]
    df = df.merge(sp, on=["dialect", "seg_id"], how="left")
    df["gender"] = df["gender"].fillna("unknown")
    return df


def score(g):
    refs, hyps = g["ref"].tolist(), g["hyp"].tolist()
    w_raw, c_raw, n = compute_wer_cer(refs, hyps, normalize=False)
    w_norm, c_norm, _ = compute_wer_cer(refs, hyps, normalize=True)
    scored = [(r, h) for r, h in zip(refs, hyps) if normalize_arabic(r)]
    loops = sum(1 for r, h in scored
                if len(h.split()) > 3 * len(normalize_arabic(r).split()) + 5)
    return pd.Series({
        "clips": len(g), "scored": n, "tag_only_skipped": len(g) - n,
        "WER_raw": w_raw, "CER_raw": c_raw, "WER_norm": w_norm, "CER_norm": c_norm,
        "possible_loops": loops,
    })


def make_tables(df):
    by_dialect = df.groupby("dialect").apply(score, include_groups=False)
    by_gender = df[df.gender.isin(["M", "F"])].groupby("gender").apply(score, include_groups=False)
    overall = score(df).to_frame("ALL (pooled)").T
    macro = by_dialect[["WER_raw", "CER_raw", "WER_norm", "CER_norm"]].mean().to_frame("AVG of dialects").T
    return by_dialect.round(2), by_gender.round(2), overall.round(2), macro.round(2)
