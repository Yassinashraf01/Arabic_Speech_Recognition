# Arabic Dialect ASR: Fine-tuning Whisper (Casablanca-style)

Phase 2 implementation of **Paper 3**: *Casablanca: Data and Models for Multidialectal Arabic Speech Recognition* (EMNLP 2024).

## Scope

Fine-tune a pretrained Whisper model on dialectal Arabic and evaluate **zero-shot vs. fine-tuned** WER/CER, per dialect, with and without text normalization. A Gradio app provides the demo.

## Team

Nada Wael (8837), Nour Ahmed (8822), Yassin Ashraf (8870), Omar Khaled (8999)

## Project structure

```
data/            dataset download + split scripts
preprocessing/   audio loading/resampling, features, text normalization
models/          model backends (Whisper)
training/        fine-tuning scripts
evaluation/      WER, CER, per-dialect tables, error analysis
checkpoints/     saved weights (not tracked by git; push to Hugging Face Hub)
notebooks/       Colab/Kaggle notebooks
app.py           Gradio demo (to be added)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Workflow

1. Download and split the dataset (`data/`)
2. Zero-shot Whisper baseline (`evaluation/`)
3. Fine-tune (`training/`)
4. Evaluate fine-tuned model, error analysis
5. Gradio demo (`app.py`)

## Status

- [x] Repo scaffold
- [ ] Dataset selected and downloaded
- [ ] Zero-shot baseline
- [ ] Preprocessing pipeline
- [ ] Fine-tuning
- [ ] Evaluation + error analysis
- [ ] Gradio demo
- [ ] Demo video

## Reference

B. Talafha et al., "Casablanca: Data and Models for Multidialectal Arabic Speech Recognition," in *Proc. EMNLP 2024*, Miami, FL, USA, pp. 21745-21758, doi: 10.18653/v1/2024.emnlp-main.1211.
