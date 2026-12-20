"""Distributed training (one process per GPU):

    torchrun --nproc_per_node 2 -m mlmd_asr.train --data /tmp/data --out runs/main --max-hours 8
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .beam import ctc_greedy
from .data import make_batches, make_loader, read_manifest, usable_for_training
from .metrics import wer
from .model import ModelConfig, MultilingualConformer
from .text import normalize
from .tokenizer import Tokenizer


def learning_rate(step, progress, d_model, warmup, factor):
    """Noam schedule, plus a linear ramp to ~0 over the last 30% because our run is short."""
    noam = factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)
    return noam * min(1.0, max(0.02, (1.0 - progress) / 0.3))


def pick_hours(rows, hours, seed=0):
    """Random subset of about `hours`, sampled evenly so the language mix is kept."""
    if not hours:
        return rows
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    out, total = [], 0.0
    for r in rows:
        if total >= hours * 3600 * 16000:
            break
        out.append(r)
        total += r["n"]
    return out


@torch.no_grad()
def validate(model, loader, rows, tok, device, amp):
    model.eval()
    sums, batches, hyps = [0.0, 0.0, 0.0], 0, {}
    for wav, lens, ys, ylens, idx in loader:
        wav, lens = wav.to(device).float() / 32768, lens.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            losses = model(wav, lens, ys.to(device), ylens.to(device))
            _, elens, _, logp = model.encode(wav, lens)
        sums = [s + float(x) for s, x in zip(sums, losses)]
        batches += 1
        logp = logp.cpu().numpy()
        for j, i in enumerate(idx):
            hyps[i] = tok.decode(ctc_greedy(logp[j, :int(elens[j])])[0])
    model.train()
    result = {"dev_loss": sums[0] / batches, "dev_ctc": sums[1] / batches, "dev_ce": sums[2] / batches}
    for c in sorted({r["corpus"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r["corpus"] == c]
        result[f"wer_{c}"] = wer([normalize(rows[i]["text"]) for i in ids], [hyps[i] for i in ids])
    scores = [v for k, v in result.items() if k.startswith("wer_")]
    result["wer_mean"] = sum(scores) / len(scores)
    return result


def average_checkpoints(paths, out, cfg):
    total = None
    for p in paths:
        state = torch.load(p, map_location="cpu", weights_only=True)["model"]
        if total is None:
            total = {k: v.double() if v.is_floating_point() else v for k, v in state.items()}
        else:
            for k, v in state.items():
                if v.is_floating_point():
                    total[k] += v.double()
    model = MultilingualConformer(cfg)
    model.load_state_dict({k: (v / len(paths)).float() if v.is_floating_point() else v for k, v in total.items()})
    model.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=0, help="train on a random subset of this many hours")
    ap.add_argument("--vocab", type=int, default=1000)
    ap.add_argument("--tokens", choices=["bpe", "char"], default="bpe")
    ap.add_argument("--char-space", choices=["natural", "distinct", "forced"], default="natural")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--max-hours", type=float, default=8.0, help="wall-clock budget; the schedule adapts to it")
    ap.add_argument("--batch-seconds", type=float, default=320, help="padded audio per GPU and step")
    ap.add_argument("--warmup", type=int, default=6000)
    ap.add_argument("--lr-factor", type=float, default=1.5)
    ap.add_argument("--average", type=int, default=5)
    ap.add_argument("--resume", default="", help="path of a last.pt to continue from")
    ap.add_argument("--model-json", default="{}", help="overrides for ModelConfig")
    a = ap.parse_args()

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = False
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    main_rank = rank == 0
    torch.manual_seed(1234 + rank)
    os.makedirs(a.out, exist_ok=True)

    rows = pick_hours([r for r in read_manifest(f"{a.data}/train.jsonl") if usable_for_training(r)], a.hours)
    dev = [r for r in read_manifest(f"{a.data}/dev.jsonl") if normalize(r["text"]) and r["n"] <= 25 * 16000]
    prefix = os.path.join(a.out, "tokenizer")
    if main_rank and not (a.resume and os.path.exists(prefix + ".model")):
        Tokenizer.train(((r["text"], r["lang"]) for r in rows), prefix, a.vocab, a.tokens, a.char_space)
    if world > 1:
        dist.barrier()
    tok = Tokenizer(prefix + ".model", a.char_space)
    cfg = ModelConfig(**{"vocab_size": len(tok), **json.loads(a.model_json)})
    model = MultilingualConformer(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-9, betas=(0.9, 0.98), eps=1e-9)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    step, epoch, history, spent = 0, 0, [], 0.0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        step, epoch, history, spent = ck["step"], ck["epoch"], ck["history"], ck["spent"]
    net = DDP(model, device_ids=[device.index] if cuda else None) if world > 1 else model
    dev_loader = make_loader(a.data, dev, tok, make_batches(dev, 200), 1)

    n_params = sum(p.numel() for p in model.parameters())
    total_steps = a.epochs * max(len(make_batches(rows, a.batch_seconds)) // world, 1)
    if main_rank:
        info = {"parameters": n_params, "train_hours": sum(r["n"] for r in rows) / 16000 / 3600,
                "utterances": len(rows), "vocab": len(tok), "tokens": a.tokens, "char_space": a.char_space,
                "gpus": world, "args": vars(a)}
        with open(f"{a.out}/info.json", "w") as f:
            json.dump(info, f, indent=2)
        print(json.dumps(info), flush=True)

    start, budget = time.time() - spent, a.max_hours * 3600 + spent
    progress, stop, last_val, kept = 0.0, False, 0.0, []
    while epoch < a.epochs and not stop:
        epoch += 1
        batches = make_batches(rows, a.batch_seconds, shuffle_seed=epoch)
        batches = batches[:len(batches) // world * world][rank::world] or batches[:1]
        loader = make_loader(a.data, rows, tok, batches, 2)
        speed_rng = random.Random(epoch * 1000 + rank)
        net.train()
        running, seen, t0 = [0.0, 0.0, 0.0], 0, time.time()
        for wav, lens, ys, ylens, _ in loader:
            step += 1
            if step % 20 == 1 or step < 20:      # rank 0 decides, so every GPU uses the same schedule
                elapsed = time.time() - start
                msg = torch.tensor([max(step / total_steps, elapsed / budget), float(elapsed > budget)],
                                   dtype=torch.float32, device=device)
                if world > 1:
                    dist.broadcast(msg, 0)
                progress, stop = float(msg[0]), bool(msg[1] > 0)
                if stop:
                    break
            lr = learning_rate(step, min(progress, 1.0), cfg.d_model, a.warmup, a.lr_factor)
            for g in optimizer.param_groups:
                g["lr"] = lr
            wav = wav.to(device, non_blocking=True).float() / 32768
            speed = speed_rng.choice([0.9, 1.0, 1.1])
            with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                loss, ctc, ce = net(wav, lens.to(device), ys.to(device), ylens.to(device), speed, True)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            for i, x in enumerate((loss.detach(), ctc, ce)):
                running[i] = running[i] + x
            seen += 1
            if main_rank and step % 100 == 0:
                print(f"epoch {epoch} step {step} loss {float(running[0]) / seen:.3f} ctc {float(running[1]) / seen:.3f} "
                      f"ce {float(running[2]) / seen:.3f} lr {lr:.2e} {seen / (time.time() - t0):.2f} step/s "
                      f"progress {progress:.0%}", flush=True)
        if main_rank and seen:
            if not math.isfinite(float(running[0])):
                print("WARNING: non-finite training loss", flush=True)
            result = {"epoch": epoch, "step": step, "hours": (time.time() - start) / 3600,
                      "train_loss": float(running[0]) / seen, "train_ctc": float(running[1]) / seen,
                      "train_ce": float(running[2]) / seen,
                      **validate(model, dev_loader, dev, tok, device, cuda)}
            history.append(result)
            print("DEV " + json.dumps({k: round(v, 3) for k, v in result.items()}), flush=True)
            path = f"{a.out}/epoch{epoch:03d}.pt"
            model.save(path)
            kept = sorted((x for x in kept + [(result["wer_mean"], path)]))
            for _, old in kept[a.average:]:
                os.remove(old)
            kept = kept[:a.average]
            with open(f"{a.out}/history.json", "w") as f:
                json.dump(history, f, indent=1)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                        "step": step, "epoch": epoch, "history": history, "spent": time.time() - start},
                       f"{a.out}/last.tmp")
            os.replace(f"{a.out}/last.tmp", f"{a.out}/last.pt")
        if world > 1:
            dist.barrier()
    if main_rank:
        if kept:
            average_checkpoints([p for _, p in kept], f"{a.out}/model.pt", cfg)
        else:
            model.save(f"{a.out}/model.pt")
        print(f"averaged {len(kept)} best checkpoints -> {a.out}/model.pt", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
