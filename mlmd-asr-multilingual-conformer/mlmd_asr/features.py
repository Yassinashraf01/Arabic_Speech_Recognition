"""Acoustic front end: 80 log-Mel bins + 3 pitch features = 83 dims, with CMVN and SpecAugment.

Everything runs on the GPU in batches. The paper uses Kaldi's pitch tracker; this one is a
lighter normalised-autocorrelation tracker that returns the same three kinds of values
(probability of voicing, normalised log-pitch, delta log-pitch).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE, HOP, WIN, N_FFT = 16000, 160, 400, 512
N_MELS, N_PITCH = 80, 3


def mel_filterbank(n_mels=N_MELS, n_fft=N_FFT, sr=SAMPLE_RATE, fmin=20.0, fmax=7600.0):
    """Triangular filters on the HTK mel scale, shape (n_fft // 2 + 1, n_mels)."""
    def to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    mel = np.linspace(to_mel(fmin), to_mel(fmax), n_mels + 2)
    hz = 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)[:, None]
    up = (freqs - hz[:-2]) / (hz[1:-1] - hz[:-2])
    down = (hz[2:] - freqs) / (hz[2:] - hz[1:-1])
    return np.maximum(0.0, np.minimum(up, down)).astype("float32")


class Frontend(nn.Module):
    def __init__(self, use_pitch=True):
        super().__init__()
        self.use_pitch = use_pitch
        self.dim = N_MELS + (N_PITCH if use_pitch else 0)
        self.register_buffer("mel", torch.from_numpy(mel_filterbank()), persistent=False)
        self.register_buffer("window", torch.hann_window(WIN), persistent=False)

    def _pitch(self, wav, mask):
        """wav (B, S), mask (B, T) -> (B, T, 3). Autocorrelation at 4 kHz, 60-400 Hz."""
        x = F.avg_pool1d(wav.unsqueeze(1), 4).squeeze(1)
        frames = F.pad(x, (100, 100)).unfold(1, 200, 40)                # 50 ms window, 10 ms hop
        frames = frames - frames.mean(-1, keepdim=True)
        acf = torch.fft.irfft(torch.fft.rfft(frames, n=512).abs().pow(2), n=512)
        lags = torch.arange(10, 67, device=wav.device)
        taper = 200.0 / (200.0 - lags)
        ncc = acf[..., 10:67] * taper / (acf[..., :1] + 1e-5)
        pov, idx = (ncc - 0.002 * (lags - 10)).max(-1)                  # prefer shorter lags
        lag = (idx + 10).float()
        lag = F.pad(lag.unsqueeze(1), (2, 2), mode="replicate").squeeze(1).unfold(1, 5, 1).median(-1).values
        pov = pov.clamp(0, 1) * mask
        logf0 = torch.log(4000.0 / lag)
        weight = pov.pow(2) + 1e-4 * mask
        mean = (logf0 * weight).sum(1, keepdim=True) / weight.sum(1, keepdim=True).clamp_min(1e-6)
        logf0 = (logf0 - mean) * mask
        delta = (torch.roll(logf0, -1, 1) - torch.roll(logf0, 1, 1)) / 2
        return torch.stack([pov, logf0, delta], -1)

    @torch.no_grad()
    def forward(self, wav, lens):
        """wav: float (B, S) in [-1, 1]; lens: samples. Returns features (B, T, D) and frame counts."""
        with torch.autocast(wav.device.type, enabled=False):
            wav = wav.float()
            spec = torch.stft(wav, N_FFT, HOP, WIN, self.window, center=True, pad_mode="constant",
                              return_complex=True).abs().pow(2)
            feats = (spec.transpose(1, 2) @ self.mel).clamp_min(1e-10).log()
            n = feats.size(1)
            flens = (lens // HOP + 1).clamp(max=n)
            mask = (torch.arange(n, device=wav.device)[None] < flens[:, None]).float()
            if self.use_pitch:
                feats = torch.cat([feats, self._pitch(wav, mask)[:, :n]], -1)
            m, cnt = mask.unsqueeze(-1), flens[:, None, None].float()
            mean = (feats * m).sum(1, keepdim=True) / cnt
            std = (((feats - mean) * m).pow(2).sum(1, keepdim=True) / cnt).sqrt()
            return (feats - mean) / (std + 1e-3) * m, flens


def spec_augment(x, flens, n_freq=2, max_f=27, n_time=5, max_t=0.05):
    """SpecAugment: independent frequency and time masks for every utterance."""
    b, t, _ = x.shape
    bins = torch.arange(N_MELS, device=x.device)[None, None]
    width = torch.rand(b, n_freq, 1, device=x.device) * max_f
    start = torch.rand(b, n_freq, 1, device=x.device) * (N_MELS - width)
    fmask = ((bins >= start) & (bins < start + width)).any(1)                       # (B, 80)
    fmask = F.pad(fmask, (0, x.size(-1) - N_MELS), value=False)
    frames = torch.arange(t, device=x.device)[None, None]
    length = flens[:, None, None].float()
    width = torch.rand(b, n_time, 1, device=x.device) * max_t * length
    start = torch.rand(b, n_time, 1, device=x.device) * (length - width)
    tmask = ((frames >= start) & (frames < start + width)).any(1)                   # (B, T)
    return x.masked_fill(fmask[:, None, :] | tmask[:, :, None], 0.0)


def speed_perturb(wav, lens, speed):
    """Kaldi-style speed perturbation by resampling; speed is 0.9, 1.0 or 1.1."""
    if abs(speed - 1.0) < 1e-6:
        return wav, lens
    import torchaudio
    orig = int(round(speed * 10))
    out = torchaudio.functional.resample(wav, orig, 10)
    return out, (lens * 10 // orig).clamp(max=out.size(1))


def sinusoid(positions, dim):
    """Sine/cosine position table, shape (len(positions), dim)."""
    div = torch.exp(torch.arange(0, dim, 2, device=positions.device).float() * -(math.log(10000.0) / dim))
    angle = positions.float()[:, None] * div
    return torch.stack([angle.sin(), angle.cos()], -1).flatten(1)
