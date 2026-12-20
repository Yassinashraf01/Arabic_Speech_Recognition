"""Manifest + raw-audio store, duration-bucketed batching and collation.

`prepare.py` writes one 16 kHz int16 file per split group plus a JSON-lines manifest whose rows
say where each utterance starts. Reading is then a cheap memory-mapped slice.
"""
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .text import normalize

SR = 16000


def read_manifest(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f]


class AudioStore:
    def __init__(self, root):
        self.root, self.maps = root, {}

    def __call__(self, row):
        name = row["file"]
        if name not in self.maps:
            self.maps[name] = np.memmap(os.path.join(self.root, name), dtype=np.int16, mode="r")
        return np.array(self.maps[name][row["offset"]:row["offset"] + row["n"]])


class SpeechDataset(Dataset):
    def __init__(self, root, rows, tokenizer):
        self.rows, self.store, self.tok = rows, AudioStore(root), tokenizer

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        return self.store(row), self.tok.encode(row["text"], row["lang"]), i


def collate(items):
    lens = torch.tensor([len(w) for w, _, _ in items])
    ylens = torch.tensor([len(y) for _, y, _ in items])
    wav = torch.zeros(len(items), int(lens.max()), dtype=torch.int16)
    ys = torch.zeros(len(items), max(int(ylens.max()), 1), dtype=torch.long)
    for i, (w, y, _) in enumerate(items):
        wav[i, :len(w)] = torch.from_numpy(w)
        ys[i, :len(y)] = torch.tensor(y, dtype=torch.long)
    return wav, lens, ys, ylens, [i for _, _, i in items]


def make_batches(rows, max_seconds, max_items=128, shuffle_seed=None):
    """Group utterances of similar length; a batch holds at most max_seconds of padded audio."""
    rng = random.Random(shuffle_seed)
    noise = (lambda: rng.uniform(0.9, 1.1)) if shuffle_seed is not None else (lambda: 1.0)
    order = sorted(range(len(rows)), key=lambda i: rows[i]["n"] * noise())
    batches, cur, longest = [], [], 0
    for i in order:
        longest_new = max(longest, rows[i]["n"])
        if cur and (longest_new * (len(cur) + 1) > max_seconds * SR or len(cur) >= max_items):
            batches.append(cur)
            cur, longest_new = [], rows[i]["n"]
        cur.append(i)
        longest = longest_new
    if cur:
        batches.append(cur)
    if shuffle_seed is not None:
        rng.shuffle(batches)
    return batches


def make_loader(root, rows, tokenizer, batches, workers=2):
    return DataLoader(SpeechDataset(root, rows, tokenizer), batch_sampler=batches, num_workers=workers,
                      collate_fn=collate, pin_memory=torch.cuda.is_available())


def usable_for_training(row, min_s=0.8, max_s=18.0):
    """Drop clips that are too short, too long, empty or whose text cannot match the audio length."""
    text = normalize(row["text"])
    seconds = row["n"] / SR
    return bool(text) and min_s <= seconds <= max_s and 1.0 <= len(text) / seconds <= 28.0
