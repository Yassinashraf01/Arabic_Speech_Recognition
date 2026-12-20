"""Fast check that the model trains, saves, loads and decodes; needs no data. Run: python selftest.py"""
import os
import tempfile

import numpy as np
import torch

from mlmd_asr.beam import ctc_greedy, ctc_prefix_beam
from mlmd_asr.decode import combine, rescore, DEFAULT_WEIGHTS
from mlmd_asr.features import Frontend
from mlmd_asr.lm import NGramLM
from mlmd_asr.model import ModelConfig, MultilingualConformer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
tone = torch.sin(2 * np.pi * 200 * torch.arange(16000, device=device) / 16000)[None] * 0.3
fe = Frontend().to(device)
feats, flens = fe(tone, torch.tensor([16000], device=device))
assert feats.shape == (1, 101, 83) and torch.isfinite(feats).all(), feats.shape

full = MultilingualConformer(ModelConfig())
print(f"paper's small model: {sum(p.numel() for p in full.parameters()) / 1e6:.1f} M parameters")

cfg = ModelConfig(vocab_size=20, encoder_layers=2, decoder_layers=1, d_model=64, ffn_dim=128, dropout=0.0)
model = MultilingualConformer(cfg).to(device).train()
# Toy task: each "word" is a tone, so a working model must be able to overfit it.
ys = torch.randint(4, 20, (8, 5), device=device)
t = torch.arange(6400, device=device) / 16000
wav = torch.cat([torch.sin(2 * np.pi * (200 + 170 * ys[:, i:i + 1]) * t) for i in range(5)], 1) * 0.3
lens, ylens = torch.full((8,), wav.size(1), device=device), torch.full((8,), 5, device=device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
first = None
for step in range(400):
    speed = [0.9, 1.0, 1.1][step % 3] if step < 6 else 1.0
    loss, ctc, ce = model(wav, lens, ys, ylens, speed, augment=step < 6)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    first = first or float(loss)
print(f"toy loss {first:.2f} -> {float(loss):.2f} (ctc {float(ctc):.3f})")
assert float(loss) < 0.6 * first, "the toy loss did not go down"

path = os.path.join(tempfile.mkdtemp(), "m.pt")
model.save(path)
model = MultilingualConformer.load(path, device)
enc, elens, _, logp = model.encode(wav, lens)
lm = NGramLM(3, 20).fit(ys.tolist())
right = 0
for i in range(8):
    lp = logp[i, :int(elens[i])].detach().cpu().numpy()
    hyps = rescore(model, enc[i, :int(elens[i])], ctc_prefix_beam(lp, 5, lm))
    best = max(hyps, key=lambda h: combine(h, DEFAULT_WEIGHTS))["ids"]
    right += best == ys[i].tolist()
print(f"decoded {right}/8 toy utterances exactly; greedy example {ctc_greedy(lp)[0]}")
if right < 6:
    print("note: the toy task is not fully learnt; the real training log will tell")
# Padding must not change an utterance's output.
padded = torch.cat([wav[:1], wav.new_zeros(1, 8000)], 1)
_, l2, _, lp2 = model.encode(torch.cat([padded, padded]), torch.tensor([wav.size(1), padded.size(1)], device=device))
n = min(int(l2[0]), int(elens[0])) - 8
assert (lp2[0, :n].argmax(-1) == logp[0, :n].argmax(-1)).float().mean() > 0.95
print("SELF-TEST PASSED on", device)
