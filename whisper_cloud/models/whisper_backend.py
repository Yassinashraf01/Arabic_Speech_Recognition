"""Fine-tuned Whisper backend (Paper 3): one simple transcribe() call for the demo app.

Quick check without the web app (repo root, venv active):
    python -m models.whisper_backend some_audio.wav
"""
import sys
import time

SAMPLE_RATE = 16000
CHUNK_SECONDS = 30          # Whisper's window; longer audio is processed in 30 s pieces
MIN_CHUNK_SECONDS = 0.1


def load_audio(path):
    """Read any audio file as mono float32 at 16 kHz."""
    import math
    import numpy as np
    import soundfile as sf
    try:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        try:                      # formats libsndfile cannot read (e.g. m4a) need librosa + ffmpeg
            import librosa
        except ImportError:
            raise RuntimeError("This file type is not supported here. Please use a WAV, MP3 or FLAC file.")
        return librosa.load(path, sr=SAMPLE_RATE, mono=True)[0]
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly
        g = math.gcd(int(rate), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, int(rate) // g)
    return np.ascontiguousarray(audio, dtype="float32")


def split_audio(audio, chunk_seconds=CHUNK_SECONDS):
    """Cut audio into pieces of at most chunk_seconds; drop pieces shorter than 0.1 s."""
    size = int(chunk_seconds * SAMPLE_RATE)
    pieces = [audio[i:i + size] for i in range(0, len(audio), size)]
    return [p for p in pieces if len(p) >= MIN_CHUNK_SECONDS * SAMPLE_RATE]


def max_new_tokens_for(seconds):
    """Output-length cap that grows with the clip length (a guard against runaway loops)."""
    return int(min(200, max(24, 10 * seconds + 12)))


def collapse_repeats(text, max_run=3, max_gram=4):
    """Demo-only clean-up: keep at most `max_run` consecutive repeats of any 1-4 word phrase.

    Used to hide the repetition loops Whisper sometimes falls into. It is NOT applied in
    the evaluation numbers reported for the project.
    """
    words = text.split()
    out, i = [], 0
    while i < len(words):
        collapsed = False
        for n in range(1, max_gram + 1):
            gram = words[i:i + n]
            if len(gram) < n:
                break
            reps = 1
            while words[i + reps * n: i + (reps + 1) * n] == gram:
                reps += 1
            if reps > max_run:
                out += gram * max_run
                i += reps * n
                collapsed = True
                break
        if not collapsed:
            out.append(words[i])
            i += 1
    return " ".join(out)


class WhisperTranscriber:
    """Loads the fine-tuned weights from `model_dir` (processor from the original Whisper)."""

    def __init__(self, model_dir="model", processor_name="openai/whisper-small", device=None):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(processor_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_dir, dtype=dtype)
        self.model = self.model.to(self.device).eval()

    def _confidence(self, feats, seqs):
        """Typical probability of each text word piece: exp(mean log-probability), measured by re-scoring the
        finished sentence with the model. This works the same for greedy and beam search, whatever
        generate() returns."""
        torch = self.torch
        eos = self.model.config.eos_token_id            # text word pieces have ids below the special tokens
        start = self.model.config.decoder_start_token_id
        seq = seqs[0]
        if int(seq[0]) != start:
            seq = torch.cat([seq.new_tensor([start]), seq])
        prompt = 1
        while prompt < len(seq) and int(seq[prompt]) >= eos:    # language / task / no-timestamps tokens
            prompt += 1
        if prompt >= len(seq):
            return None
        out = self.model(input_features=feats, decoder_input_ids=seq[:-1].unsqueeze(0))
        logp = torch.log_softmax(out.logits[0].float(), dim=-1)
        targets = seq[1:]
        picked = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        keep = torch.zeros_like(picked, dtype=torch.bool)
        keep[prompt - 1:] = True                                # targets after the prompt
        keep &= targets < eos                                   # text pieces only
        if not bool(keep.any()):
            return None
        return float(torch.exp(picked[keep].mean()))

    def _decode_chunk(self, chunk, num_beams):
        torch = self.torch
        feats = self.processor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
        feats = feats.to(self.device, self.model.dtype)
        with torch.no_grad():
            seqs = self.model.generate(
                feats, language="ar", task="transcribe", num_beams=num_beams,
                max_new_tokens=max_new_tokens_for(len(chunk) / SAMPLE_RATE))
            if not hasattr(seqs, "shape"):                      # a dict-like result: take its sequences
                seqs = seqs["sequences"]
            text = self.processor.batch_decode(seqs, skip_special_tokens=True)[0].strip()
            try:
                confidence = self._confidence(feats, seqs)
            except Exception as e:
                import traceback
                traceback.print_exc()                           # shows in the Streamlit log
                confidence = None
                self.last_conf_error = f"{type(e).__name__}: {e}"[:300]
        return text, confidence

    def transcribe(self, audio_path, num_beams=1, trim_repeats=True):
        started = time.time()
        audio = load_audio(audio_path)
        texts, confs = [], []
        self.last_conf_error = None
        for chunk in split_audio(audio):
            text, conf = self._decode_chunk(chunk, num_beams)
            texts.append(text)
            if conf is not None:
                confs.append(conf)
        text = " ".join(t for t in texts if t)
        if trim_repeats:
            text = collapse_repeats(text)
        return {"text": text,
                "confidence": sum(confs) / len(confs) if confs else None,
                "confidence_error": getattr(self, "last_conf_error", None),
                "audio_seconds": len(audio) / SAMPLE_RATE,
                "seconds": time.time() - started}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m models.whisper_backend <audio file> [model folder]")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    asr = WhisperTranscriber(sys.argv[2] if len(sys.argv) > 2 else "model")
    print(asr.transcribe(sys.argv[1]))
