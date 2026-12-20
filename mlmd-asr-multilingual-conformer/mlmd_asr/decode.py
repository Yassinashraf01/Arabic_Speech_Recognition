"""Joint CTC/attention decoding and the high-level Transcriber used by the demo.

1. CTC prefix beam search, optionally with an n-gram LM, proposes an n-best list.
2. The attention decoder rescores it: ctc_w * CTC + (1 - ctc_w) * attention + lm_w * LM + bonus * length.
The paper (ESPnet) combines the same CTC and attention scores inside one beam search.
"""
import math
import os
import time

import numpy as np
import torch

from .beam import ctc_greedy, ctc_prefix_beam
from .lm import NGramLM
from .model import MultilingualConformer
from .text import script
from .tokenizer import Tokenizer

DEFAULT_WEIGHTS = {"ctc": 0.3, "lm": 0.2, "bonus": 0.5}


def combine(hyp, w):
    """hyp: dict with ctc, att, lm log-probabilities and the token count n."""
    return w["ctc"] * hyp["ctc"] + (1 - w["ctc"]) * hyp["att"] + w["lm"] * hyp["lm"] + w["bonus"] * hyp["n"]


def rescore(model, enc, nbest):
    """nbest from ctc_prefix_beam -> list of dicts with every score component."""
    att = model.score_nbest(enc, [h[0] for h in nbest])
    return [dict(ids=ids, ctc=c, lm=l, att=x, n=len(ids)) for (ids, c, l), x in zip(nbest, att)]


def load_audio(path):
    """Read any format libsndfile or ffmpeg understands, as 16 kHz mono float32."""
    import soundfile as sf
    from scipy.signal import resample_poly
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        import subprocess
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()
    x = x.mean(1)
    g = math.gcd(sr, 16000)
    return x if sr == 16000 else resample_poly(x, 16000 // g, sr // g).astype("float32")


def split_on_silence(x, max_s=14.0, search_s=5.0, sr=16000):
    """Cut long audio at the quietest 0.2 s window inside the last `search_s` of every chunk."""
    chunks, start, win = [], 0, int(0.2 * sr)
    while len(x) - start > max_s * sr:
        lo, hi = start + int((max_s - search_s) * sr), start + int(max_s * sr)
        energy = np.convolve(x[lo:hi] ** 2, np.ones(win) / win, mode="valid")[::80]
        cut = lo + int(energy.argmin()) * 80 + win // 2
        chunks.append((start, cut))
        start = cut
    if len(x) - start >= 0.1 * sr or not chunks:
        chunks.append((start, len(x)))
    return chunks


class Transcriber:
    """Loads a release folder: model.pt, tokenizer.model and optional lm.pkl.gz, decoding.json."""

    def __init__(self, folder, device=None):
        import json
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = MultilingualConformer.load(os.path.join(folder, "model.pt"), self.device)
        self.tok = Tokenizer(os.path.join(folder, "tokenizer.model"))
        lm_path, w_path = os.path.join(folder, "lm.pkl.gz"), os.path.join(folder, "decoding.json")
        self.lm = NGramLM.load(lm_path) if os.path.exists(lm_path) else None
        self.weights = dict(DEFAULT_WEIGHTS)
        if os.path.exists(w_path):
            with open(w_path) as f:
                self.weights = json.load(f)["weights"]

    @torch.inference_mode()
    def transcribe(self, audio, beam=10, method="beam"):
        """audio: path or 16 kHz float array. Returns text, confidence, alternatives, per-word scripts, timing."""
        t0 = time.time()
        x = load_audio(audio) if isinstance(audio, (str, os.PathLike)) else np.asarray(audio, dtype="float32")
        if len(x) < 1600:
            raise ValueError("The recording is shorter than 0.1 seconds.")
        segments = []
        for s, e in split_on_silence(x):
            piece = torch.from_numpy(np.ascontiguousarray(x[s:e]))[None].to(self.device)
            if piece.size(1) < 1600:
                continue
            enc, elens, _, logp = self.model.encode(piece, torch.tensor([piece.size(1)], device=self.device))
            logp = logp[0, :int(elens[0])].cpu().numpy()
            greedy, conf = ctc_greedy(logp)
            alts = [(self.tok.decode(greedy), conf)]
            if method == "beam":
                hyps = rescore(self.model, enc[0, :int(elens[0])], ctc_prefix_beam(logp, beam, self.lm))
                scores = np.array([combine(h, self.weights) for h in hyps])
                post = np.exp(scores - scores.max())
                post /= post.sum()
                merged = {}
                for h, p in zip(hyps, post):
                    text = self.tok.decode(h["ids"])
                    merged[text] = merged.get(text, 0.0) + float(p)
                alts = sorted(merged.items(), key=lambda kv: -kv[1])
            segments.append({"start": s / 16000, "end": e / 16000, "text": alts[0][0],
                             "confidence": conf, "alternatives": alts[:5]})
        text = " ".join(s["text"] for s in segments if s["text"])
        length = sum(s["end"] - s["start"] for s in segments) or 1.0
        took = time.time() - t0
        return {"text": text, "segments": segments, "scripts": [script(w) for w in text.split()],
                "confidence": sum(s["confidence"] * (s["end"] - s["start"]) for s in segments) / length,
                "audio_seconds": len(x) / 16000, "seconds": took, "rtf": took / (len(x) / 16000)}
