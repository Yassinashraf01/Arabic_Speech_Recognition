"""Fine-tune Whisper on Casablanca (train/dev roles come from splits.csv).

Run from the repo root:  python -m training.train_whisper --help
"""
import argparse
import os
from dataclasses import dataclass

import pandas as pd
import torch
from datasets import Audio, concatenate_datasets, load_dataset
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperForConditionalGeneration, WhisperProcessor)

from evaluation.metrics import compute_wer_cer
from preprocessing.text import raw_text

DIALECTS = ["Algeria", "Egypt", "Jordan", "Mauritania", "Morocco", "Palestine", "UAE", "Yemen"]
BASE = "/content/drive/MyDrive/asr_project"


def build_split(role, splits_csv, max_clips=None):
    """All Casablanca `validation` clips assigned to `role` (train/dev) in splits.csv."""
    sp = pd.read_csv(splits_csv, dtype={"seg_id": str})
    parts = []
    for d in DIALECTS:
        ids = set(sp[(sp.dialect == d) & (sp.role == role)].seg_id)
        ds = load_dataset("UBC-NLP/Casablanca", d, split="validation")
        ds = ds.filter(lambda s: s in ids, input_columns="seg_id")
        # keep clips that fit Whisper's 30 s window and have real (non tag-only) text
        ds = ds.filter(lambda t, sec: bool(raw_text(t)) and sec <= 30.0,
                       input_columns=["transcription", "duration"])
        parts.append(ds.cast_column("audio", Audio(sampling_rate=16000)))
    ds = concatenate_datasets(parts)
    if max_clips:
        ds = ds.shuffle(seed=0).select(range(min(max_clips, len(ds))))
    return ds


class ClipDataset(torch.utils.data.Dataset):
    """Returns raw audio + cleaned text; features are computed per batch in the collator.

    A few clips cannot be decoded (e.g. "No audio frame"). Those are skipped by falling
    back to the next clip, and the index is printed so it can be reported.
    """

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        n = len(self.ds)
        for k in range(5):
            j = (i + k) % n
            try:
                ex = self.ds[j]
                arr = ex["audio"]["array"]
                if len(arr) < 1600:
                    raise ValueError("clip shorter than 0.1 s")
                return {"array": arr, "text": raw_text(ex["transcription"])}
            except Exception as e:
                print(f"[skip] clip {j} unreadable: {type(e).__name__}", flush=True)
        raise RuntimeError(f"5 unreadable clips in a row starting at {i}")


@dataclass
class Collator:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, feats):
        batch = self.processor.feature_extractor(
            [f["array"] for f in feats], sampling_rate=16000, return_tensors="pt")
        lab = self.processor.tokenizer([f["text"] for f in feats], padding=True, return_tensors="pt")
        ids = lab["input_ids"].masked_fill(lab["attention_mask"].ne(1), -100)
        if (ids[:, 0] == self.decoder_start_token_id).all():
            ids = ids[:, 1:]
        batch["labels"] = ids
        return batch


def make_compute_metrics(processor):
    tok = processor.tokenizer

    def fn(pred):
        preds = pred.predictions.copy()
        preds[preds == -100] = tok.pad_token_id
        labels = pred.label_ids.copy()
        labels[labels == -100] = tok.pad_token_id
        hyps = [h.strip() for h in tok.batch_decode(preds, skip_special_tokens=True)]
        refs = tok.batch_decode(labels, skip_special_tokens=True)
        wer, cer, _ = compute_wer_cer(refs, hyps, normalize=True)
        return {"wer_norm": wer, "cer_norm": cer}

    return fn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="openai/whisper-small")
    p.add_argument("--output_dir", default=f"{BASE}/whisper_small_ft")
    p.add_argument("--splits_csv", default=f"{BASE}/splits.csv")
    p.add_argument("--epochs", type=float, default=4)
    p.add_argument("--max_steps", type=int, default=-1, help="overrides epochs (for dry runs)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--eval_steps", type=int, default=200)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--max_train_clips", type=int, default=None)
    p.add_argument("--max_dev_clips", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    processor = WhisperProcessor.from_pretrained(a.model)
    processor.tokenizer.set_prefix_tokens(language="arabic", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(a.model)
    model.generation_config.language = "arabic"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    train = ClipDataset(build_split("train", a.splits_csv, a.max_train_clips))
    dev = ClipDataset(build_split("dev", a.splits_csv, a.max_dev_clips))
    print(f"train clips: {len(train)}  dev clips: {len(dev)}")

    args = Seq2SeqTrainingArguments(
        output_dir=a.output_dir,
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        per_device_eval_batch_size=16,
        learning_rate=a.lr,
        warmup_steps=100,
        lr_scheduler_type="linear",
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        fp16=True,
        eval_strategy="steps", eval_steps=a.eval_steps,
        save_strategy="steps", save_steps=a.save_steps, save_total_limit=1,
        predict_with_generate=True, generation_max_length=128,
        logging_steps=25,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
        seed=42,
    )
    trainer = Seq2SeqTrainer(
        model=model, args=args, train_dataset=train, eval_dataset=dev,
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        compute_metrics=make_compute_metrics(processor),
        processing_class=processor,
    )
    has_ckpt = os.path.isdir(a.output_dir) and any(d.startswith("checkpoint-") for d in os.listdir(a.output_dir))
    trainer.train(resume_from_checkpoint=True if (a.resume and has_ckpt) else None)
    final = os.path.join(a.output_dir, "final")
    trainer.save_model(final)
    processor.save_pretrained(final)
    print("saved final model to", final)


if __name__ == "__main__":
    main()
