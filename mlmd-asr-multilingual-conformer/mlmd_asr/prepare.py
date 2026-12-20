"""Download every corpus and convert it to 16 kHz mono int16 + manifests.

    python -m mlmd_asr.prepare --out /tmp/data --sada /kaggle/input/.../sada2022 [--quick]

Training mix follows the paper's proportions (about 70% Arabic, 20% English, 10% French).
No code-switching corpus is used for training, as in the paper.
"""
import argparse
import io
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import time
import traceback

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfFileSystem, hf_hub_download
from scipy.signal import resample_poly

from .text import normalize, script
from .translit import build_glm

SR = 16000
MGB3, MGB5 = "ArabicSpeech/MGB-3", "ArabicSpeech/MGB-5"
CV, LIBRI, CASA = "fixie-ai/common_voice_17_0", "openslr/librispeech_asr", "UBC-NLP/Casablanca"
MIXAT, EGYCS = "sqrk/mixat-tri", "MohamedRashad/arabic-english-code-switching"
COUNTRIES = ["Algeria", "Egypt", "Jordan", "Mauritania", "Morocco", "Palestine", "UAE", "Yemen"]


def to_int16(x, sr):
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def _decode(job):
    meta, blob = job
    try:
        x, sr = sf.read(io.BytesIO(blob), dtype="float32")
        return meta, to_int16(x, sr)
    except Exception:
        return meta, None


def _sada_file(job):
    path, segs = job
    out = []
    try:
        with sf.SoundFile(path) as f:
            for meta, start, end in segs:
                f.seek(min(int(start * f.samplerate), f.frames))
                out.append((meta, to_int16(f.read(int((end - start) * f.samplerate), dtype="float32"), f.samplerate)))
    except Exception:
        pass
    return out


class Writer:
    """Appends utterances of one corpus to <split>.bin and <split>.jsonl."""

    def __init__(self, out, split):
        self.name = f"{split}.bin"
        self.f = open(os.path.join(out, self.name), "wb")
        self.m = open(os.path.join(out, f"{split}.jsonl"), "w", encoding="utf8")
        self.pos, self.hours = 0, {}

    def add(self, meta, wav):
        if wav is None or len(wav) < SR // 4:
            return 0.0
        self.f.write(wav.tobytes())
        self.m.write(json.dumps({**meta, "file": self.name, "offset": self.pos, "n": len(wav)},
                                ensure_ascii=False) + "\n")
        self.pos += len(wav)
        h = len(wav) / SR / 3600
        self.hours[meta["corpus"]] = self.hours.get(meta["corpus"], 0) + h
        return h

    def close(self):
        self.f.close()
        self.m.close()


def parquet_rows(repo, path, tmp):
    """Yield rows of one Hub parquet file, then delete it."""
    for attempt in range(4):
        try:
            local = hf_hub_download(repo, path, repo_type="dataset", local_dir=tmp)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(15 * (attempt + 1))
    for batch in pq.ParquetFile(local).iter_batches(64):
        yield from batch.to_pylist()
    os.remove(local)


class Preparer:
    def __init__(self, out, quick):
        self.out, self.quick, self.tmp = out, quick, os.path.join(out, "_dl")
        os.makedirs(self.tmp, exist_ok=True)
        self.pool = mp.Pool(max(os.cpu_count(), 2))
        self.log = {}

    def hub(self, writer, repo, files, to_meta, hours=1e9, limit=None, keep=lambda r: True):
        """Stream Hub parquet files through the decoder pool until `hours` or `limit` is reached."""
        limit = min(limit or 10 ** 9, 150 if self.quick else 10 ** 9)
        total = count = 0
        for path in files[:1] if self.quick else files:
            def jobs():
                for r in parquet_rows(repo, path, self.tmp):
                    if keep(r) and r["audio"] and r["audio"].get("bytes"):
                        yield to_meta(r), r["audio"]["bytes"]
            it = jobs()
            while total < hours and count < limit:
                chunk = [j for _, j in zip(range(min(256, limit - count)), it)]
                if not chunk:
                    break
                for meta, wav in self.pool.map(_decode, chunk, chunksize=8):
                    total += writer.add(meta, wav)
                    count += 1
            if total >= hours or count >= limit:
                break
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.makedirs(self.tmp, exist_ok=True)

    def sada(self, writer, root, csv, hours, limit=None, min_s=1.0, max_s=18.0, seed=0):
        """Saudi TV broadcast (Najdi, Hijazi, Gulf, some MSA): stands in for Aljazeera QASR."""
        import pandas as pd
        df = pd.read_csv(os.path.join(root, csv))
        df = df[df.SegmentLength.between(min_s, max_s) & ~df.Environment.astype(str).str.startswith("Music")]
        df = df[df.SpeakerDialect.isin(["Najdi", "Hijazi", "Khaliji", "ModernStandardArabic", "Egyptian",
                                        "Levantine", "Yemeni", "Shamali", "Janubi"])]
        df = df[df.GroundTruthText.notna() & ~df.GroundTruthText.astype(str).str.contains("واضح")]
        if limit:
            df = df.sample(min(limit, len(df)), random_state=seed)
        files = sorted(df.FileName.unique())
        random.Random(seed).shuffle(files)
        groups, jobs, total = df.groupby("FileName"), [], 0.0
        for name in files[:4] if self.quick else files:
            if total >= hours:
                break
            segs = []
            for r in groups.get_group(name).itertuples():
                meta = dict(id=r.SegmentID, text=r.GroundTruthText, corpus="SADA", lang="ar", dialect=r.SpeakerDialect,
                            gender=str(r.SpeakerGender)[:1].lower(), age=str(r.SpeakerAge).split(" --")[0])
                segs.append((meta, r.SegmentStart, r.SegmentEnd))
                total += r.SegmentLength / 3600
            jobs.append((os.path.join(root, name), segs))
        for result in self.pool.imap_unordered(_sada_file, jobs):
            for meta, wav in result:
                writer.add(meta, wav)


def m_mgb(corpus, dialect):
    def f(r):
        refs = [r[k] for k in sorted(r) if k.startswith("text_annotater") and r[k]] or [r["text"]]
        return dict(id=r["id"], text=refs[0], refs=refs, corpus=corpus, lang="ar", dialect=dialect)
    return f


def m_cv(corpus, lang, dialect):
    return lambda r: dict(id=os.path.basename(r["path"]), text=r["sentence"], corpus=corpus, lang=lang, dialect=dialect,
                          gender=(r["gender"] or "")[:1], age=r["age"] or "")


def m_libri(corpus):
    return lambda r: dict(id=r["id"], text=r["text"], corpus=corpus, lang="en", dialect="English")


def m_casa(country):
    return lambda r: dict(id=r["seg_id"], text=r["transcription"], corpus="Casablanca", lang="ar", dialect=country,
                          gender={"M": "m", "F": "f"}.get(r["gender"], ""))


def shards(folder, split, total, take=None, start=0):
    idx = range(total) if take is None else [int(start + i * total / take) % total for i in range(take)]
    return [f"{folder}/{split}-{i:05d}-of-{total:05d}.parquet" for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sada", default="", help="folder that holds train.csv, valid.csv, test.csv and batch_*")
    ap.add_argument("--hours", type=float, default=200, help="target size of the training set")
    ap.add_argument("--quick", action="store_true", help="a few hundred clips per corpus, to test the pipeline")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p, start, failures = Preparer(a.out, a.quick), time.time(), []

    def step(name, fn):
        try:
            fn()
            print(f"[{(time.time() - start) / 60:6.1f} min] {name} done", flush=True)
        except Exception:
            failures.append(name)
            print(f"!! {name} FAILED\n{traceback.format_exc()[-1500:]}", flush=True)

    scale = a.hours / 200
    # ---------------------------------------------------------------- training
    w = Writer(a.out, "train")
    step("MGB-3 train", lambda: p.hub(w, MGB3, ["data/train.parquet"], m_mgb("MGB3", "Egyptian")))
    step("MGB-5 train", lambda: p.hub(w, MGB5, ["data/train.parquet"], m_mgb("MGB5", "Moroccan")))
    step("Common Voice ar train", lambda: p.hub(w, CV, shards("ar", "train", 8), m_cv("CV-ar", "ar", "MSA"), 35 * scale))
    half = 20 * scale
    for part, total in (("clean.100", None), ("other.500", None)):
        def libri(part=part):
            names = sorted(x.split("/", 3)[-1] for x in HfFileSystem().glob(f"datasets/{LIBRI}/all/train.{part}/*.parquet"))
            pick = [names[int(i * len(names) / 4)] for i in range(4)]
            p.hub(w, LIBRI, pick, m_libri("Libri"), half)
        step(f"LibriSpeech {part}", libri)
    step("Common Voice fr train", lambda: p.hub(w, CV, shards("fr", "train", 42, 3), m_cv("CV-fr", "fr", "French"), half))
    if a.sada:
        arabic = sum(w.hours.get(k, 0) for k in ("MGB3", "MGB5", "CV-ar"))
        step("SADA train", lambda: p.sada(w, a.sada, "train.csv", max(0.7 * a.hours - arabic, 5)))
    w.close()
    # ---------------------------------------------------------------- development
    d = Writer(a.out, "dev")
    step("MGB-3 dev", lambda: p.hub(d, MGB3, ["data/dev.parquet"], m_mgb("MGB3", "Egyptian"), limit=250))
    step("MGB-5 dev", lambda: p.hub(d, MGB5, ["data/dev.parquet"], m_mgb("MGB5", "Moroccan"), limit=250))
    step("CV ar dev", lambda: p.hub(d, CV, shards("ar", "validation", 8, 1), m_cv("CV-ar", "ar", "MSA"), limit=250))
    step("CV fr dev", lambda: p.hub(d, CV, shards("fr", "validation", 8, 1), m_cv("CV-fr", "fr", "French"), limit=200))
    step("Libri dev", lambda: p.hub(d, LIBRI, ["all/validation.clean/0000.parquet"], m_libri("Libri"), limit=200))
    if a.sada:
        step("SADA dev", lambda: p.sada(d, a.sada, "valid.csv", 5, limit=250))
    d.close()
    # ---------------------------------------------------------------- test
    t = Writer(a.out, "test")
    step("MGB-3 test", lambda: p.hub(t, MGB3, ["data/test.parquet"], m_mgb("MGB3", "Egyptian")))
    step("MGB-5 test", lambda: p.hub(t, MGB5, ["data/test.parquet"], m_mgb("MGB5", "Moroccan")))
    step("CV ar test", lambda: p.hub(t, CV, shards("ar", "test", 8, 4), m_cv("CV-ar", "ar", "MSA"), limit=2500))
    step("CV fr test", lambda: p.hub(t, CV, shards("fr", "test", 8, 2), m_cv("CV-fr", "fr", "French"), limit=1500))
    step("Libri clean test", lambda: p.hub(t, LIBRI, ["all/test.clean/0000.parquet"], m_libri("Libri-clean"), limit=1500))
    step("Libri other test", lambda: p.hub(t, LIBRI, ["all/test.other/0000.parquet"], m_libri("Libri-other"), limit=1500))
    for c in COUNTRIES[:2] if a.quick else COUNTRIES:
        step(f"Casablanca {c}", lambda c=c: p.hub(t, CASA, [f"{c}/test-{i:05d}-of-00002.parquet" for i in (0, 1)], m_casa(c)))

    def mixat():
        meta = lambda r: dict(id="mixat", text=r["transcript"], corpus="Mixat-CS", lang="ar", dialect="Emirati-English")
        p.hub(t, MIXAT, shards("data", "test", 8), meta,
              keep=lambda r: r["language"] == "CS" and 1000 <= int(r["duration_ms"]) <= 30000)
    step("Mixat test (Emirati-English code-switching)", mixat)

    def egycs():
        seen = set()

        def keep(r):
            s = r["sentence"] or ""
            kinds = {script(x) for x in normalize(s).split()}
            ok = {"latin", "arabic"} <= kinds and s not in seen
            seen.add(s)
            return ok
        meta = lambda r: dict(id="egycs", text=r["sentence"], corpus="Egy-CS", lang="ar", dialect="Egyptian-English")
        p.hub(t, EGYCS, shards("data", "train", 3, 1), meta, limit=1200, keep=keep)
    step("Egyptian-English code-switching test", egycs)
    if a.sada:
        step("SADA test", lambda: p.sada(t, a.sada, "test.csv", 99, limit=2500))
    t.close()

    def glm():
        fs, pairs = HfFileSystem(), []
        for path in shards("data", "train", 11)[:2 if a.quick else 11]:
            with fs.open(f"datasets/{MIXAT}/{path}") as f:
                tab = pq.ParquetFile(f).read(columns=["transcript", "transliteration"]).to_pylist()
            pairs += [(r["transcript"], r["transliteration"]) for r in tab]
        table = build_glm(pairs)
        with open(os.path.join(a.out, "glm.json"), "w", encoding="utf8") as f:
            json.dump(table, f, ensure_ascii=False, indent=0)
        print("  GLM entries:", len(table))
    step("Transliteration map from Mixat train", glm)
    if not os.path.exists(os.path.join(a.out, "glm.json")):
        with open(os.path.join(a.out, "glm.json"), "w") as f:
            f.write("{}")

    summary = {"train_hours": w.hours, "dev_hours": d.hours, "test_hours": t.hours, "failed": failures}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"TOTAL training audio: {sum(w.hours.values()):.1f} h")


if __name__ == "__main__":
    main()
