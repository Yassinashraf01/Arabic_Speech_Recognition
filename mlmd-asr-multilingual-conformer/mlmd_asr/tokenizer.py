"""BPE or character tokenizer (SentencePiece) that also applies the character space."""
import os

import sentencepiece as spm

from .text import from_charspace, normalize, to_charspace

BLANK, UNK, BOS, EOS = 0, 1, 2, 3


class Tokenizer:
    def __init__(self, model_path, char_space="natural"):
        self.sp = spm.SentencePieceProcessor(model_file=str(model_path))
        self.char_space = char_space

    @classmethod
    def train(cls, rows, prefix, vocab_size=1000, kind="bpe", char_space="natural"):
        """rows: iterable of (text, lang). kind: 'bpe' or 'char'."""
        corpus = f"{prefix}.txt"
        with open(corpus, "w", encoding="utf8") as f:
            for text, lang in rows:
                f.write(to_charspace(normalize(text), lang, char_space) + "\n")
        spm.SentencePieceTrainer.train(
            input=corpus, model_prefix=prefix, model_type=kind, vocab_size=vocab_size,
            character_coverage=1.0 if kind == "bpe" else 0.99995, normalization_rule_name="identity",
            pad_id=BLANK, unk_id=UNK, bos_id=BOS, eos_id=EOS, hard_vocab_limit=False,
            input_sentence_size=400000, shuffle_input_sentence=True, minloglevel=2)
        os.remove(corpus)
        return cls(f"{prefix}.model", char_space)

    def __len__(self):
        return self.sp.get_piece_size()

    def encode(self, text, lang="ar"):
        return self.sp.encode(to_charspace(normalize(text), lang, self.char_space))

    def decode(self, ids):
        text = self.sp.decode([int(i) for i in ids if i > EOS])
        return " ".join(from_charspace(text).split())
