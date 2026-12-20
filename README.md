# Arabic Speech Recognition

Phase 2 of our speech recognition project: two approaches to dialectal Arabic ASR, each based on a paper from our Phase 1 report.

| | Multilingual Conformer | Fine-tuned Whisper |
|---|---|---|
| Based on | Paper 2: Chowdhury et al., Interspeech 2021 [1] | Paper 3: Talafha et al. (Casablanca), EMNLP 2024 [2] |
| Idea | One model for Arabic, English and French, trained from scratch | Adapt a pretrained Whisper model to dialectal Arabic |
| Main training data | 200.7 h from six corpora | Casablanca, 8 dialects |
| Code | [`mlmd-asr-multilingual-conformer/`](mlmd-asr-multilingual-conformer) | repository root |
| Demo | Streamlit app | – |

**Team:** Nada Wael (8837), Nour Ahmed (8822), Yassin Ashraf (8870), Omar Khaled (8999)

## Contents

- [Quick start: run the demo](#quick-start-run-the-demo)
- [Repository structure](#repository-structure)
- [Part 1: Multilingual Conformer](#part-1-multilingual-conformer)
- [Part 2: Fine-tuned Whisper](#part-2-fine-tuned-whisper)
- [Status](#status)
- [Data licences](#data-licences)
- [References](#references)

## Quick start: run the demo

The trained Conformer is included, so no training or GPU is needed. Python 3.13 is recommended.

```bash
cd mlmd-asr-multilingual-conformer
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Record or upload speech and press **Transcribe**. The page shows the text, a confidence score and alternative transcripts. No language or dialect has to be chosen.

## Repository structure

```
mlmd-asr-multilingual-conformer/   Part 1: Multilingual Conformer
  app.py                           Streamlit demo
  mlmd_asr/                        data, model, training, decoding, evaluation
  release/                         trained weights, results, figures
  selftest.py, tests/              checks that need no data

preprocessing/                     Part 2: text normalisation
training/                          Whisper fine-tuning script
evaluation/                        transcription, WER/CER, per-dialect tables
results/                           data splits and zero-shot results
data/, models/, checkpoints/, notebooks/   placeholders (large files are not tracked)
```

---

## Part 1: Multilingual Conformer

A scaled-down, from-scratch PyTorch implementation of [1]. One model transcribes MSA, Arabic dialects, English and French, and is never told which one it hears.

```
audio 16 kHz -> speed perturbation -> 80 log-Mel + 3 pitch -> CMVN -> SpecAugment
      -> conv subsampling (/4) -> 8 Conformer layers -+-> CTC head ------------+
                                                      +-> 4-layer Transformer -+-> joint decoding -> text
```

Speed perturbation and SpecAugment are used only in training.

### Results

30.1 M parameters, 50 epochs, about 7 hours on two T4 GPUs. WER and CER are in percent; lower is better.

| Test set | WER | CER | WER in the paper |
|---|---|---|---|
| LibriSpeech clean (English) | 16.6 | 6.2 | 8.6 |
| LibriSpeech other (English) | 31.6 | 14.4 | 16.5 |
| Common Voice (MSA) | 28.2 | 11.1 | – |
| Common Voice (French) | 40.6 | 16.5 | 18.2 |
| SADA (Saudi) | 44.0 | 18.9 | – |
| MGB-3 (Egyptian) | 50.8 | 24.2 | 35.2 |
| MGB-5 (Moroccan) | 64.8 | 32.8 | 61.3 |
| Mixat (Emirati-English) | 57.5 | 27.0 | – |
| Egyptian-English | 71.7 | 44.1 | – |
| Casablanca (7 countries) | 74.6 | 35.4 | – |

The paper's numbers come from its large model, trained on about 1,000 hours. Our LibriSpeech and French tests use up to 1,500 clips each, and the French test uses a different Common Voice version, so those comparisons are approximate.

![Word error rate by test set](mlmd-asr-multilingual-conformer/release/wer_by_test_set.png)

![Casablanca word error rate by country](mlmd-asr-multilingual-conformer/release/wer_by_dialect.png)

Breakdowns by dialect, gender and age, code-switching scores and the error analysis are in [`RESULTS.md`](mlmd-asr-multilingual-conformer/release/RESULTS.md).

### What matches the paper and what does not

| Item | Paper | This implementation |
|---|---|---|
| Architecture | Main results use a large model; its small one has 8/4 layers, 256-dim, 4 heads, 2048 FFN, kernel 15 | Same as the paper's small model |
| Loss | 0.3 CTC + 0.7 cross-entropy | Same, with label smoothing 0.1 |
| Features | 80 log-Mel + pitch, CMVN | Same sizes, own pitch tracker, CMVN per utterance |
| Augmentation | Speed 0.9/1.0/1.1, SpecAugment | Same, one random speed per batch |
| Units | BPE, 1,000 for the small model | Same |
| Optimiser | Noam, 20,000 warm-up steps, 50 epochs | Noam, 6,000 warm-up steps, 50 epochs, ramp-down at the end |
| Arabic data | QASR (642 h), MGB-3, MGB-5 | MGB-3, MGB-5, Common Voice, SADA. QASR needs a request form |
| English and French data | TED-LIUM, LibriSpeech, MGB-1, Common Voice | LibriSpeech, Common Voice |
| Total | About 1,000 h | 200.7 h with the same 70/20/10 mix. MGB-5 repeats its audio per annotator, so unique audio is roughly 170 h |
| Decoding | Not described in detail | CTC prefix beam search + n-gram LM, rescored by the attention decoder |
| Code-switching tests | ESCWA.CS, QASR.CS, DACS | Mixat and an Egyptian-English set. No code-switching corpus in training |
| Transliteration map | QCRI system | Learnt from the Mixat training split, letter rules for unseen words |

### Code

All files are in `mlmd-asr-multilingual-conformer/mlmd_asr/`.

| File | Role |
|---|---|
| `prepare.py`, `data.py` | Download, resample to 16 kHz, manifests, batching |
| `text.py`, `tokenizer.py` | Transcript normalisation, character spaces, BPE or character units |
| `features.py` | Log-Mel, pitch, CMVN, SpecAugment, speed perturbation |
| `model.py` | Conformer encoder, Transformer decoder, joint loss |
| `train.py` | Training loop, validation, learning-rate schedule, checkpoints |
| `beam.py`, `lm.py`, `decode.py` | Greedy and beam decoding, n-gram LM, rescoring |
| `metrics.py`, `translit.py` | WER, CER, transliterated WER, Code-Mixing Index |
| `evaluate.py`, `report.py` | Test scores, breakdowns, error analysis, figures |
| `whisper_baseline.py` | Zero-shot Whisper-small as an outside reference |

### Train it again

Needs Linux and two 16 GB GPUs. Run from `mlmd-asr-multilingual-conformer/`:

```bash
python -m pip install -r requirements-train.txt
python selftest.py
python -m mlmd_asr.prepare --out /tmp/data --sada /path/to/sada2022 --hours 200
torchrun --nproc_per_node 2 -m mlmd_asr.train --data /tmp/data --out runs/main --max-hours 9
python -m mlmd_asr.evaluate --data /tmp/data --run runs/main --out release
python -m mlmd_asr.whisper_baseline --data /tmp/data --out release
python -m mlmd_asr.report --release release
```

If `release/` already holds the `model.pt.part*` files from this repository, use a different `--out` and `--release` folder.

### Limits

- Mixed Arabic-English is weak. English words are often written in Arabic letters.
- Error rates differ a lot between dialects: 59.6% for the UAE and 88.3% for Mauritania on Casablanca.
- Casablanca was scored on seven countries, because the Jordan files failed to download during evaluation.
- Gender and age labels exist only for some corpora, and the groups differ in content, so gaps are not pure bias estimates.
- The Egyptian-English set comes from YouTube. Speaker overlap with MGB-3 cannot be ruled out.

---

## Part 2: Fine-tuned Whisper

Follows [2]: fine-tune a pretrained Whisper model on the Casablanca dataset and compare **zero-shot vs. fine-tuned** WER and CER for each dialect, with and without text normalisation.

### Setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Data

`results/splits.csv` assigns each clip a role: 6,138 train, 681 dev and 6,818 test. Train and dev come from Casablanca's validation split, and test is its official test split.

### Zero-shot results (Whisper-small, test split)

| Dialect | WER raw | CER raw | WER normalised | CER normalised |
|---|---|---|---|---|
| Jordan | 66.1 | 26.9 | 60.0 | 24.3 |
| Palestine | 72.4 | 31.0 | 67.1 | 28.5 |
| UAE | 82.5 | 40.7 | 75.9 | 37.0 |
| Yemen | 83.8 | 40.2 | 76.5 | 36.3 |
| Egypt | 83.4 | 45.1 | 79.2 | 42.7 |
| Algeria | 100.8 | 54.7 | 99.6 | 52.8 |
| Morocco | 105.9 | 58.1 | 103.7 | 56.3 |
| Mauritania | 107.0 | 69.3 | 106.2 | 67.3 |

By gender, normalised WER is 84.8 for female and 84.2 for male speakers. WER above 100% means the model inserted many extra words. These scores use different text normalisation from Part 1, so the two parts are not directly comparable.

### Fine-tuning

```bash
python -m training.train_whisper --splits_csv results/splits.csv --output_dir checkpoints/whisper_small_ft
```

Defaults: `openai/whisper-small`, 4 epochs, learning rate 1e-5, batch size 8 with 2 gradient accumulation steps. It needs a GPU.

| File | Role |
|---|---|
| `preprocessing/text.py` | Removes diacritics and punctuation, unifies hamza forms |
| `training/train_whisper.py` | Fine-tuning |
| `evaluation/transcribe.py` | Batch transcription |
| `evaluation/metrics.py`, `report.py` | WER/CER, per-dialect and per-gender tables |

---

## Status

**Multilingual Conformer**
- [x] Data preparation, training and evaluation
- [x] Error analysis and breakdown by dialect, gender and age
- [x] Streamlit demo

**Fine-tuned Whisper**
- [x] Dataset splits and text normalisation
- [x] Zero-shot baseline
- [x] Fine-tuning script
- [ ] Fine-tuned model and results
- [ ] Error analysis

**Both**
- [ ] Demo video

## Data licences

| Dataset | Licence |
|---|---|
| MGB-3, MGB-5 | Research use, see arabicspeech.org |
| SADA | CC BY-NC-SA 4.0 |
| Casablanca | CC BY-NC-ND 4.0 |
| Mixat | CC BY-NC-SA 4.0 |
| LibriSpeech | CC BY 4.0 |
| Common Voice | CC0 |

Several of these are non-commercial, so treat the trained weights as research-only.

## References

[1] S. A. Chowdhury, A. Hussein, A. Abdelali, and A. Ali, "Towards one model to rule all: Multilingual strategy for dialectal code-switching Arabic ASR," in *Proc. Interspeech*, Brno, Czechia, 2021, pp. 2466–2470, doi: 10.21437/Interspeech.2021-1809.

[2] B. Talafha et al., "Casablanca: Data and models for multidialectal Arabic speech recognition," in *Proc. EMNLP*, Miami, FL, USA, 2024, pp. 21745–21758, doi: 10.18653/v1/2024.emnlp-main.1211.
