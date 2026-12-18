"""Batch transcription with a Whisper model (used for zero-shot and fine-tuned runs)."""
import torch
from tqdm.auto import tqdm


def transcribe(model, processor, ds, batch_size=16, max_new_tokens=128):
    """Transcribe every clip in `ds` (audio column already cast to 16 kHz). Returns list[str]."""
    hyps = []
    for i in tqdm(range(0, len(ds), batch_size)):
        batch = ds[i:i + batch_size]
        arrays = [a["array"] for a in batch["audio"]]
        feats = processor(arrays, sampling_rate=16000, return_tensors="pt").input_features
        feats = feats.to(model.device, model.dtype)
        with torch.no_grad():
            ids = model.generate(feats, language="ar", task="transcribe",
                                 num_beams=1, max_new_tokens=max_new_tokens)
        hyps += [h.strip() for h in processor.batch_decode(ids, skip_special_tokens=True)]
    return hyps
