# One multilingual Conformer for dialectal and code-switching Arabic ASR

A scaled-down, from-scratch PyTorch implementation of

> S. A. Chowdhury, A. Hussein, A. Abdelali, and A. Ali, "Towards one model to rule all: Multilingual strategy for
> dialectal code-switching Arabic ASR," in *Proc. Interspeech*, 2021, pp. 2466–2470, doi: 10.21437/Interspeech.2021-1809.

One model transcribes MSA, Arabic dialects, English and French. It is never told which language or dialect it hears.

```
audio 16 kHz -> speed perturbation -> 80 log-Mel + 3 pitch -> CMVN -> SpecAugment
      -> conv subsampling (/4) -> 8 Conformer layers -+-> CTC head ------------+
                                                      +-> 4-layer Transformer -+-> joint decoding -> text
```

## Files

| File | Role |
|---|---|
| `mlmd_asr/prepare.py` | Downloads the corpora, resamples to 16 kHz mono, writes manifests |
| `mlmd_asr/text.py` | Transcript normalisation and the natural / distinct / forced character spaces |
| `mlmd_asr/tokenizer.py` | BPE or character units |
| `mlmd_asr/features.py` | Log-Mel, pitch, CMVN, SpecAugment, speed perturbation |
| `mlmd_asr/model.py` | Conformer encoder, Transformer decoder, joint loss |
| `mlmd_asr/train.py` | Training loop, validation, learning-rate schedule, checkpoints, averaging |
| `mlmd_asr/beam.py`, `lm.py`, `decode.py` | Greedy and beam decoding, n-gram LM, attention rescoring |
| `mlmd_asr/metrics.py`, `translit.py` | WER, CER, multi-reference WER, transliterated WER, Code-Mixing Index |
| `mlmd_asr/evaluate.py`, `report.py` | Test-set scores, dialect/gender/age breakdown, error analysis, figures |
| `mlmd_asr/whisper_baseline.py` | Zero-shot Whisper-small as an outside reference |
| `app.py` | Streamlit demo |
| `selftest.py`, `tests/` | Checks that need no data |

## What matches the paper and what does not

| Item | Paper | Here |
|---|---|---|
| Architecture | Small: 8/4 layers, 256-dim, 4 heads, 2048 FFN, kernel 15 (its main results use the large one) | Same as the paper's small model |
| Loss | 0.3 CTC + 0.7 cross-entropy | Same; label smoothing 0.1 added |
| Features | 80 log-Mel + Kaldi pitch, CMVN | Same sizes; own autocorrelation pitch tracker; CMVN per utterance |
| Augmentation | Speed 0.9/1.0/1.1, SpecAugment | Same; one random speed per batch instead of tripling the data |
| Units | BPE, 1,000 for the small model | Same |
| Optimiser | Noam, 20,000 warm-up steps, 50 epochs | Noam, 6,000 warm-up steps, linear ramp-down at the end, stops on a time budget |
| Arabic data | QASR (642 h), MGB-3, MGB-5 | MGB-3, MGB-5, Common Voice Arabic, SADA. QASR needs a request form |
| English, French | TED-LIUM, LibriSpeech, MGB-1; Common Voice | LibriSpeech; Common Voice |
| Total | about 1,000 h | 200.7 h, same 70/20/10 mix. MGB-5 repeats its audio once per annotator (42 h), so unique audio is roughly 170 h |
| Decoding | Not described in detail | CTC prefix beam + n-gram LM, rescored by the attention decoder |
| Code-switching tests | ESCWA.CS, QASR.CS, DACS | Mixat (Emirati-English) and an Egyptian-English set; no code-switching corpus in training |
| Transliteration map | QCRI system | Learnt from Mixat *train* transliterations, letter rules for unseen words |

Because of the smaller data and model, word error rates are expected to be clearly higher than the paper's. The numbers
in `release/RESULTS.md` are produced by the run itself.

## Run it

`requirements.txt` holds only what the web demo needs; `requirements-train.txt` adds training and evaluation.

```bash
pip install -r requirements-train.txt
python selftest.py                       # no data needed
streamlit run app.py                     # demo with the trained weights in ./release, CPU is enough
```

Training from scratch (Linux with two 16 GB GPUs):

```bash
python -m mlmd_asr.prepare --out /tmp/data --sada /path/to/sada2022 --hours 200
torchrun --nproc_per_node 2 -m mlmd_asr.train --data /tmp/data --out runs/main --max-hours 8
python -m mlmd_asr.evaluate --data /tmp/data --run runs/main --out release
python -m mlmd_asr.report --release release
```

The paper's character-space study (Fig. 2) uses the same commands with `--hours 100` and `--char-space distinct`,
`--char-space forced`, or `--tokens char --vocab 120`.

## Limits

- Casablanca was scored on seven countries: the Jordan files failed to download during the evaluation run.
- Dialects with little training data (North African ones other than Moroccan, Levantine) will score worst.
- Gender and age labels exist only for some corpora, and the groups differ in content, so gaps are not pure bias estimates.
- The Egyptian-English test set comes from YouTube. Overlap of speakers with MGB-3 cannot be ruled out.

## Data licences

MGB-3/MGB-5: research use, see arabicspeech.org. SADA: CC BY-NC-SA 4.0. Casablanca: CC BY-NC-ND 4.0. Mixat: CC BY-NC-SA 4.0.
LibriSpeech: CC BY 4.0. Common Voice: CC0. Several of these are non-commercial, so treat the weights as research-only.
