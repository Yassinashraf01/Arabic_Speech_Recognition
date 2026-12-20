"""Small token n-gram language model with Witten-Bell interpolation (no external dependency)."""
import collections
import gzip
import math
import pickle


class NGramLM:
    def __init__(self, order=4, vocab_size=1000):
        self.order, self.vocab_size = order, vocab_size
        self.counts = collections.defaultdict(dict)   # history tuple -> {token: count}
        self.totals = {}

    def fit(self, sequences, bos=2, eos=3, min_count=2):
        for seq in sequences:
            seq = [bos] + list(seq) + [eos]
            for i in range(1, len(seq)):
                for n in range(self.order):
                    if i - n < 0:
                        break
                    table = self.counts[tuple(seq[i - n:i])]
                    table[seq[i]] = table.get(seq[i], 0) + 1
        # Rare long histories take most of the memory and help least.
        self.counts = {h: t for h, t in self.counts.items() if len(h) < 2 or sum(t.values()) >= min_count}
        self.totals = {h: sum(t.values()) for h, t in self.counts.items()}
        return self

    def logp(self, history, token) -> float:
        """log P(token | history); history is a sequence that starts with bos."""
        p = 1.0 / self.vocab_size
        for n in range(self.order):
            if n > len(history):
                break
            h = tuple(history[len(history) - n:])
            table = self.counts.get(h)
            if table is None:
                break
            kinds, total = len(table), self.totals[h]
            p = (table.get(token, 0) + kinds * p) / (total + kinds)
        return math.log(p)

    def save(self, path):
        with gzip.open(path, "wb", compresslevel=4) as f:
            pickle.dump((self.order, self.vocab_size, self.counts, self.totals), f)

    @classmethod
    def load(cls, path):
        """Only load files you created yourself: pickle can run code."""
        lm = cls()
        with gzip.open(path, "rb") as f:
            lm.order, lm.vocab_size, lm.counts, lm.totals = pickle.load(f)
        return lm
