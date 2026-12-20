"""Conformer encoder + Transformer decoder trained with joint CTC / cross-entropy (Sec. 2)."""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import Frontend, sinusoid, spec_augment, speed_perturb

BLANK, BOS, EOS, IGNORE = 0, 2, 3, -100


@dataclass
class ModelConfig:
    """Defaults are the paper's *small* architecture (Sec. 4.2)."""
    vocab_size: int = 1000
    encoder_layers: int = 8
    decoder_layers: int = 4
    d_model: int = 256
    heads: int = 4
    ffn_dim: int = 2048
    conv_kernel: int = 15
    dropout: float = 0.1
    ctc_weight: float = 0.3            # alpha in L = alpha * L_ctc + (1 - alpha) * L_ce
    label_smoothing: float = 0.1
    use_pitch: bool = True


class FeedForward(nn.Sequential):
    def __init__(self, d, hidden, p, act=nn.SiLU):
        super().__init__(nn.LayerNorm(d), nn.Linear(d, hidden), act(), nn.Dropout(p),
                         nn.Linear(hidden, d), nn.Dropout(p))


class RelPosSelfAttention(nn.Module):
    """Multi-head self-attention with Transformer-XL relative positions."""

    def __init__(self, d, heads, p):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.norm = nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.pos = nn.Linear(d, d, bias=False)
        self.u = nn.Parameter(torch.empty(heads, 1, self.dk))
        self.v = nn.Parameter(torch.empty(heads, 1, self.dk))
        nn.init.xavier_uniform_(self.u)
        nn.init.xavier_uniform_(self.v)
        self.drop, self.drop_out = nn.Dropout(p), nn.Dropout(p)

    @staticmethod
    def rel_shift(x):
        """(B, h, T, 2T-1) indexed by offset T-1..-(T-1) -> (B, h, T, T) indexed by key position."""
        b, h, t, n = x.shape
        x = torch.cat([x.new_zeros(b, h, t, 1), x], -1).view(b, h, n + 1, t)
        return x[:, :, 1:].view(b, h, t, n)[..., :t]

    def forward(self, x, pos, pad):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        p = self.pos(pos).view(1, -1, self.h, self.dk).transpose(1, 2)
        content = (q + self.u) @ k.transpose(-2, -1)
        position = self.rel_shift((q + self.v) @ p.transpose(-2, -1))
        score = ((content + position) / math.sqrt(self.dk)).float()
        score = score.masked_fill(pad[:, None, None], -1e9)
        attn = self.drop(score.softmax(-1).to(v.dtype))
        return self.drop_out(self.out((attn @ v).transpose(1, 2).reshape(b, t, d)))


class ConvModule(nn.Module):
    def __init__(self, d, kernel, p):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pw1, self.pw2 = nn.Conv1d(d, 2 * d, 1), nn.Conv1d(d, d, 1)
        self.dw = nn.Conv1d(d, d, kernel, padding=(kernel - 1) // 2, groups=d)
        self.bn, self.drop = nn.BatchNorm1d(d), nn.Dropout(p)

    def forward(self, x, pad):
        x = F.glu(self.pw1(self.norm(x).transpose(1, 2)), dim=1)
        x = self.dw(x.masked_fill(pad[:, None], 0.0))
        return self.drop(self.pw2(F.silu(self.bn(x))).transpose(1, 2))


class ConformerLayer(nn.Module):
    """Half FFN -> self-attention -> convolution -> half FFN -> LayerNorm."""

    def __init__(self, c: ModelConfig):
        super().__init__()
        self.ff1 = FeedForward(c.d_model, c.ffn_dim, c.dropout)
        self.attn = RelPosSelfAttention(c.d_model, c.heads, c.dropout)
        self.conv = ConvModule(c.d_model, c.conv_kernel, c.dropout)
        self.ff2 = FeedForward(c.d_model, c.ffn_dim, c.dropout)
        self.norm = nn.LayerNorm(c.d_model)

    def forward(self, x, pos, pad):
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn(x, pos, pad)
        x = x + self.conv(x, pad)
        return self.norm(x + 0.5 * self.ff2(x))


class Encoder(nn.Module):
    def __init__(self, c: ModelConfig, feat_dim):
        super().__init__()
        d = c.d_model
        self.d = d
        self.subsample = nn.Sequential(nn.Conv2d(1, d, 3, 2), nn.ReLU(), nn.Conv2d(d, d, 3, 2), nn.ReLU())
        self.proj = nn.Linear(d * (((feat_dim - 1) // 2 - 1) // 2), d)
        self.drop = nn.Dropout(c.dropout)
        self.layers = nn.ModuleList(ConformerLayer(c) for _ in range(c.encoder_layers))

    def forward(self, feats, flens):
        x = self.subsample(feats.unsqueeze(1))                         # (B, d, T/4, F/4)
        x = self.drop(self.proj(x.transpose(1, 2).flatten(2)) * math.sqrt(self.d))
        t = x.size(1)
        lens = (((flens - 1) // 2 - 1) // 2).clamp(min=1, max=t)
        pad = torch.arange(t, device=x.device)[None] >= lens[:, None]
        pos = self.drop(sinusoid(torch.arange(t - 1, -t, -1, device=x.device), self.d).to(x.dtype))
        for layer in self.layers:
            x = layer(x, pos, pad)
        return x, lens, pad


class CrossOrSelfAttention(nn.Module):
    def __init__(self, d, heads, p):
        super().__init__()
        self.h, self.p = heads, p
        self.q, self.k, self.v, self.out = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, mem, mask):
        """mask: boolean, True = may attend; broadcastable to (B, h, query, key)."""
        def split(y):
            return y.view(y.size(0), y.size(1), self.h, -1).transpose(1, 2)
        y = F.scaled_dot_product_attention(split(self.q(x)), split(self.k(mem)), split(self.v(mem)),
                                           attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        return self.out(y.transpose(1, 2).flatten(2))


class DecoderLayer(nn.Module):
    """Masked self-attention -> cross-attention -> FFN (pre-norm)."""

    def __init__(self, c: ModelConfig):
        super().__init__()
        d = c.d_model
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = CrossOrSelfAttention(d, c.heads, c.dropout)
        self.cross_attn = CrossOrSelfAttention(d, c.heads, c.dropout)
        self.ff = FeedForward(d, c.ffn_dim, c.dropout, nn.ReLU)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, causal, mem, mem_mask):
        y = self.n1(x)
        x = x + self.drop(self.self_attn(y, y, causal))
        x = x + self.drop(self.cross_attn(self.n2(x), mem, mem_mask))
        return x + self.ff(x)


class Decoder(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.d = c.d_model
        self.embed = nn.Embedding(c.vocab_size, c.d_model)
        nn.init.normal_(self.embed.weight, std=c.d_model ** -0.5)
        self.drop = nn.Dropout(c.dropout)
        self.layers = nn.ModuleList(DecoderLayer(c) for _ in range(c.decoder_layers))
        self.norm, self.out = nn.LayerNorm(c.d_model), nn.Linear(c.d_model, c.vocab_size)

    def forward(self, ys, mem, mem_pad):
        n = ys.size(1)
        pos = sinusoid(torch.arange(n, device=ys.device), self.d)
        x = self.drop(self.embed(ys) * math.sqrt(self.d) + pos)
        # Padding sits only on the right, so the causal mask alone keeps it out of real positions.
        causal = torch.ones(n, n, dtype=torch.bool, device=ys.device).tril()[None, None]
        mem_mask = ~mem_pad[:, None, None]
        for layer in self.layers:
            x = layer(x, causal, mem, mem_mask)
        return self.out(self.norm(x))


class MultilingualConformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.frontend = Frontend(cfg.use_pitch)
        self.encoder = Encoder(cfg, self.frontend.dim)
        self.decoder = Decoder(cfg)
        self.ctc = nn.Linear(cfg.d_model, cfg.vocab_size)

    def encode(self, wav, lens):
        """Return encoder states, their lengths, the padding mask and CTC log-probabilities."""
        feats, flens = self.frontend(wav, lens)
        enc, elens, pad = self.encoder(feats, flens)
        return enc, elens, pad, self.ctc(enc).float().log_softmax(-1)

    def forward(self, wav, lens, ys, ylens, speed=1.0, augment=False):
        """wav (B, S), ys (B, L) padded with 0. Returns (loss, ctc loss, ce loss)."""
        if speed != 1.0:
            with torch.no_grad():
                wav, lens = speed_perturb(wav, lens, speed)
        feats, flens = self.frontend(wav, lens)
        if augment:
            feats = spec_augment(feats, flens)
        enc, elens, pad = self.encoder(feats, flens)

        logp = self.ctc(enc).float().log_softmax(-1).transpose(0, 1)
        n_tokens = ylens.sum().clamp(min=1)
        ctc = F.ctc_loss(logp, ys, elens, ylens, blank=BLANK, reduction="sum", zero_infinity=True) / n_tokens

        b, n = ys.shape
        valid = torch.arange(n + 1, device=ys.device)[None]
        ys_in = torch.cat([ys.new_full((b, 1), BOS), ys], 1)
        target = torch.cat([ys, ys.new_zeros(b, 1)], 1)
        target = target.masked_fill(valid == ylens[:, None], EOS).masked_fill(valid > ylens[:, None], IGNORE)
        logits = self.decoder(ys_in, enc, pad).float()
        ce = F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=IGNORE,
                             label_smoothing=self.cfg.label_smoothing)
        a = self.cfg.ctc_weight
        return a * ctc + (1 - a) * ce, ctc.detach(), ce.detach()

    @torch.no_grad()
    def score_nbest(self, enc, hyps):
        """Attention log P(hyp | audio) for each token list; enc is one utterance, (T, d)."""
        n = max(len(h) for h in hyps)
        dev = enc.device
        ys = torch.zeros(len(hyps), n, dtype=torch.long, device=dev)
        for i, h in enumerate(hyps):
            ys[i, :len(h)] = torch.tensor(h, dtype=torch.long, device=dev)
        ylens = torch.tensor([len(h) for h in hyps], device=dev)
        mem = enc[None].expand(len(hyps), -1, -1)
        pad = torch.zeros(mem.shape[:2], dtype=torch.bool, device=dev)
        logp = self.decoder(torch.cat([ys.new_full((len(hyps), 1), BOS), ys], 1), mem, pad).float().log_softmax(-1)
        idx = torch.arange(n + 1, device=dev)[None]
        target = torch.cat([ys, ys.new_zeros(len(hyps), 1)], 1).masked_fill(idx == ylens[:, None], EOS)
        score = logp.gather(-1, target[..., None])[..., 0]
        return score.masked_fill(idx > ylens[:, None], 0.0).sum(1).tolist()

    def save(self, path, half=True, **extra):
        state = {k: (v.half() if half and v.is_floating_point() else v).cpu() for k, v in self.state_dict().items()}
        torch.save({"config": asdict(self.cfg), "model": state, **extra}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(ModelConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["model"])
        return model.float().to(device).eval()
