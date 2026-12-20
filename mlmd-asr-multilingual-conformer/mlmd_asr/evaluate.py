"""Decode dev + test, tune decoding weights on dev only, and write every table the report needs.

    python -m mlmd_asr.evaluate --data /tmp/data --run runs/main --out release
"""
import argparse
import collections
import itertools
import json
import multiprocessing as mp
import os
import shutil
import time

import torch

from .beam import ctc_greedy, ctc_prefix_beam
from .data import make_batches, make_loader, read_manifest, usable_for_training
from .decode import combine, rescore
from .lm import NGramLM
from .metrics import align, cer, cmi, multi_ref_wer, wer
from .model import MultilingualConformer
from .text import normalize, ortho_normalize, script, strip_accents
from .tokenizer import Tokenizer
from .translit import Transliterator

_LM = None
CS_SETS = ("Mixat-CS", "Egy-CS")
# Table 2 and Table 3 of the paper, for the test sets we share with it.
PAPER = {"MGB3": 35.2, "MGB5": 61.3, "Libri-clean": 8.6, "Libri-other": 16.5, "CV-fr": 18.2}


def _init(path):
    global _LM
    _LM = NGramLM.load(path)


def _beam(logp):
    return ctc_prefix_beam(logp, beam=8, lm=_LM)


def decode_set(model, tok, root, rows, pool, device, batch_seconds=200):
    """Return per-utterance [(greedy text, scored n-best)] and the encoder/total run time."""
    out = [None] * len(rows)
    loader = make_loader(root, rows, tok, make_batches(rows, batch_seconds), 1)
    t0 = time.time()
    for wav, lens, _, _, idx in loader:
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            enc, elens, _, logp = model.encode(wav.to(device).float() / 32768, lens.to(device))
            logps = [logp[j, :int(elens[j])].cpu().numpy() for j in range(len(idx))]
            nbests = pool.map(_beam, logps)
            for j, i in enumerate(idx):
                hyps = rescore(model, enc[j, :int(elens[j])], nbests[j])
                for h in hyps:
                    h["text"] = tok.decode(h["ids"])
                out[i] = (tok.decode(ctc_greedy(logps[j])[0]), hyps)
    return out, time.time() - t0


def pick(decoded, w):
    return [max(hyps, key=lambda h: combine(h, w))["text"] for _, hyps in decoded]


def tune(rows, decoded):
    """Grid search on the dev set; the score is the mean WER over corpora."""
    refs, best = [normalize(r["text"]) for r in rows], None
    corpora = sorted({r["corpus"] for r in rows})
    for c, l, b in itertools.product([0.2, 0.3, 0.5, 0.7, 1.0], [0.0, 0.1, 0.2, 0.3, 0.5], [0.0, 0.5, 1.0]):
        w = {"ctc": c, "lm": l, "bonus": b}
        hyps = pick(decoded, w)
        score = 0.0
        for name in corpora:
            ids = [i for i, r in enumerate(rows) if r["corpus"] == name]
            score += wer([refs[i] for i in ids], [hyps[i] for i in ids]) / len(corpora)
        if best is None or score < best[0]:
            best = (score, w)
    return best


def error_class(ref, hyp):
    """Name the likely cause of one substitution (the categories of Sec. 5.2)."""
    if ortho_normalize(ref) == ortho_normalize(hyp):
        return "alif/ya/ta-marbuta/hamza spelling"
    if script(ref) != script(hyp):
        return "wrong script (partial or full transliteration)"
    strip = str.maketrans("", "", "اويىأإآ")
    if script(ref) == "arabic" and ref.translate(strip) == hyp.translate(strip):
        return "long vowel written or dropped"
    dialect = str.maketrans("ثذظ", "تدض")
    if script(ref) == "arabic" and ref.translate(dialect) == hyp.translate(dialect):
        return "dialectal consonant (th/t, dh/d)"
    if len(ref) > 2 and (ref in hyp or hyp in ref):
        return "prefix or suffix attached/missing"
    return "different word"


def score(rows, hyps, glm, charspace):
    fold = strip_accents if charspace == "forced" else (lambda t: t)
    refs = [fold(normalize(r["text"])) for r in rows]
    res = {"utterances": len(rows), "hours": round(sum(r["n"] for r in rows) / 16000 / 3600, 2),
           "WER": wer(refs, hyps), "CER": cer(refs, hyps),
           "WER_ortho": wer([ortho_normalize(t) for t in refs], [ortho_normalize(t) for t in hyps])}
    if any(len(r.get("refs", [])) > 1 for r in rows):
        multi = [[fold(normalize(t)) for t in r.get("refs", [r["text"]])] for r in rows]
        res["WER"], res["WER_best_ref"] = multi_ref_wer(multi, hyps)
        res["WER_ortho"] = multi_ref_wer([[ortho_normalize(t) for t in m] for m in multi],
                                         [ortho_normalize(h) for h in hyps])[0]
    if rows[0]["corpus"] in CS_SETS:
        res["TW"] = wer([glm(t) for t in refs], [glm(t) for t in hyps])
        res["CMI"] = sum(map(cmi, refs)) / len(refs)
        latin = hit = 0
        for r, h in zip(refs, hyps):
            for op, rw, _ in align(r.split(), h.split()):
                if rw and script(rw) == "latin":
                    latin += 1
                    hit += op == "ok"
        res["latin_word_recall"] = 100.0 * hit / max(latin, 1)
    return res


def breakdown(rows, hyps, key, min_words=300):
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        groups[r.get(key) or "unknown"].append(i)
    table = {}
    for g, ids in groups.items():
        refs = [normalize(rows[i]["text"]) for i in ids]
        words = sum(len(t.split()) for t in refs)
        if words >= min_words:
            h = [hyps[i] for i in ids]
            table[g] = {"WER": wer(refs, h), "CER": cer(refs, h), "utterances": len(ids), "words": words}
    return table


def analyse_errors(rows, hyps, top=12):
    ops, classes, subs = collections.Counter(), collections.Counter(), collections.Counter()
    for r, h in zip(rows, hyps):
        for op, a, b in align(normalize(r["text"]).split(), h.split()):
            ops[op] += 1
            if op == "sub":
                classes[error_class(a, b)] += 1
                subs[(a, b)] += 1
    n = max(ops["ok"] + ops["sub"] + ops["del"], 1)
    return {"substitution_rate": 100 * ops["sub"] / n, "deletion_rate": 100 * ops["del"] / n,
            "insertion_rate": 100 * ops["ins"] / n,
            "substitution_causes": {k: round(100 * v / max(ops["sub"], 1), 1) for k, v in classes.most_common()},
            "top_substitutions": [[a, b, c] for (a, b), c in subs.most_common(top)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="max utterances per test corpus and dialect")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.run}/info.json") as f:
        info = json.load(f)
    space = info["char_space"]
    tok = Tokenizer(f"{a.run}/tokenizer.model", space)
    lm_path = f"{a.out}/lm.pkl.gz"
    train = [r for r in read_manifest(f"{a.data}/train.jsonl") if usable_for_training(r)]
    NGramLM(4, len(tok)).fit(tok.encode(r["text"], r["lang"]) for r in train).save(lm_path)
    print("n-gram LM ready", flush=True)
    pool = mp.get_context("spawn").Pool(max(os.cpu_count(), 2), _init, (lm_path,))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultilingualConformer.load(f"{a.run}/model.pt", device)
    glm = Transliterator.load(f"{a.data}/glm.json")

    ok = lambda r: normalize(r["text"]) and r["n"] <= 30 * 16000
    dev = [r for r in read_manifest(f"{a.data}/dev.jsonl") if ok(r)]
    decoded, _ = decode_set(model, tok, a.data, dev, pool, device)
    dev_wer, weights = tune(dev, decoded)
    with open(f"{a.out}/decoding.json", "w") as f:
        json.dump({"weights": weights, "dev_wer_mean": dev_wer}, f, indent=2)
    print("decoding weights tuned on dev:", weights, f"mean dev WER {dev_wer:.2f}", flush=True)

    seen, sets = collections.Counter(), collections.defaultdict(list)
    for r in read_manifest(f"{a.data}/test.jsonl"):
        key = (r["corpus"], r["dialect"])
        if ok(r) and (not a.limit or seen[key] < a.limit):
            seen[key] += 1
            sets[r["corpus"]].append(r)
    results = {}
    with open(f"{a.out}/hypotheses.jsonl", "w", encoding="utf8") as hyp_file:
        for corpus, rows in sets.items():
            decoded, secs = decode_set(model, tok, a.data, rows, pool, device)
            hyps = pick(decoded, weights)
            res = {"overall": score(rows, hyps, glm, space)}
            res["overall"]["WER_greedy_ctc"] = wer([normalize(r["text"]) for r in rows], [g for g, _ in decoded])
            res["overall"]["paper_WER"] = PAPER.get(corpus)
            res["overall"]["rtf"] = secs / (res["overall"]["hours"] * 3600 + 1e-9)
            for key in ("dialect", "gender", "age"):
                table = breakdown(rows, hyps, key)
                if len(table) > 1:
                    res[key] = table
            res["errors"] = analyse_errors(rows, hyps)
            results[corpus] = res
            for r, h in zip(rows, hyps):
                hyp_file.write(json.dumps({"corpus": corpus, "dialect": r["dialect"], "id": r["id"], "ref": normalize(r["text"]),
                                           "hyp": h}, ensure_ascii=False) + "\n")
            print(corpus, json.dumps({k: round(v, 2) for k, v in res["overall"].items() if v is not None}), flush=True)
    pool.close()

    with open(f"{a.data}/summary.json") as f:
        data = json.load(f)
    with open(f"{a.out}/results.json", "w", encoding="utf8") as f:
        json.dump({"info": info, "data": data, "decoding": weights, "results": results}, f, ensure_ascii=False, indent=1)
    model.save(f"{a.out}/model.pt", step="averaged")
    shutil.copy(f"{a.run}/tokenizer.model", a.out)
    shutil.copy(f"{a.data}/glm.json", a.out)
    for name in ("info.json", "history.json"):
        if os.path.exists(f"{a.run}/{name}"):
            shutil.copy(f"{a.run}/{name}", a.out)


if __name__ == "__main__":
    main()
