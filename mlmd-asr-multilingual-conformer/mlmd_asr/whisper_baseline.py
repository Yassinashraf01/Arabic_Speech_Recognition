"""Zero-shot Whisper on a sample of the same test sets: a modern reference point, not our model.

    python -m mlmd_asr.whisper_baseline --data /tmp/data --out release
"""
import argparse
import collections
import json

import torch

from .data import AudioStore, read_manifest
from .metrics import cer, multi_ref_wer
from .text import normalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--per-set", type=int, default=300)
    a = ap.parse_args()
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    proc = WhisperProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model).to(device, dtype).eval()
    sets, store = collections.defaultdict(list), AudioStore(a.data)
    for r in read_manifest(f"{a.data}/test.jsonl"):
        if normalize(r["text"]) and r["n"] <= 30 * 16000:
            sets[r["corpus"]].append(r)
    out = {}
    for corpus, rows in sets.items():
        rows = rows[::max(len(rows) // a.per_set, 1)][:a.per_set]
        hyps = []
        for i in range(0, len(rows), 16):
            chunk = rows[i:i + 16]
            x = proc([store(r).astype("float32") / 32768 for r in chunk], sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                ids = model.generate(x.input_features.to(device, dtype), language=chunk[0]["lang"], task="transcribe",
                                     max_new_tokens=200)
            hyps += [normalize(t) for t in proc.batch_decode(ids, skip_special_tokens=True)]
        refs = [normalize(r["text"]) for r in rows]
        w = multi_ref_wer([[normalize(t) for t in r.get("refs", [r["text"]])] for r in rows], hyps)[0]
        out[corpus] = {"WER": w, "CER": cer(refs, hyps), "utterances": len(rows)}
        print("Whisper", corpus, out[corpus], flush=True)
    with open(f"{a.out}/whisper_baseline.json", "w") as f:
        json.dump({"model": a.model, "results": out}, f, indent=1)


if __name__ == "__main__":
    main()
