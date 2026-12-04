import json
import math
import os
import random
import re
import hashlib
import unicodedata
import warnings
from collections import Counter

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .config import (
    EOS_IDX, EXPECTED_TEST_HASH, MAX_TRAIN_LEN, MIN_FREQ, PAD_IDX, SEED, SOS_IDX,
    SPECIALS, UNK_IDX,
)


def load_and_split(path="spa.txt"):
    with open(path, "r", encoding="utf-8") as f:
        raw_pairs = [line.strip().split("\t")[:2] for line in f if "\t" in line]

    filtered_pairs = [
        (en, es) for en, es in raw_pairs
        if 8 <= len(en.split()) <= 120 and len(es.split()) <= 120
    ]

    rng = random.Random(23)
    rng.shuffle(filtered_pairs)

    n = len(filtered_pairs)
    n_train = int(0.80 * n)
    n_val = int(0.10 * n)

    train_pairs = filtered_pairs[:n_train]
    val_pairs = filtered_pairs[n_train:n_train + n_val]
    test_pairs = filtered_pairs[n_train + n_val:]

    test_hash = hashlib.sha256("\n".join([p[0] for p in test_pairs]).encode()).hexdigest()[:12]
    return train_pairs, val_pairs, test_pairs, test_hash


# audit.json detecta si la particion cambia entre sesiones
def check_audit(train_pairs, val_pairs, test_pairs, test_hash, save_dir):
    audit = {
        "n_train": len(train_pairs), "n_val": len(val_pairs), "n_test": len(test_pairs),
        "test_hash": test_hash,
    }
    print(f"Train: {audit['n_train']} | Val: {audit['n_val']} | Test: {audit['n_test']}")
    print(f"SHA-256 Test Audit ID: {test_hash}")

    if test_hash != EXPECTED_TEST_HASH:
        warnings.warn(
            f"El hash ({test_hash}) difiere del registrado en config.py ({EXPECTED_TEST_HASH}). "
            "Probablemente es otra version de spa.txt; reportalo y usa siempre la misma copia."
        )

    path = os.path.join(save_dir, "audit.json")
    if os.path.exists(path):
        with open(path) as f:
            previous = json.load(f)
        if previous != audit:
            raise RuntimeError(
                f"La particion cambio respecto a la sesion anterior: {previous} vs {audit}. "
                "Usa el mismo data/spa.txt de antes o borra checkpoints/audit.json."
            )
    else:
        with open(path, "w") as f:
            json.dump(audit, f, indent=2)
    return audit


def clean_text(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("'", "").replace("’", "")   # don't -> dont
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return clean_text(text).split()


class Vocab:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        assert self.itos[:4] == SPECIALS

    @classmethod
    def build(cls, sentences, min_freq=MIN_FREQ):
        counter = Counter(tok for s in sentences for tok in tokenize(s))
        words = sorted((w for w, c in counter.items() if c >= min_freq),
                       key=lambda w: (-counter[w], w))
        return cls(SPECIALS + words)

    def __len__(self):
        return len(self.itos)

    def encode(self, text, add_sos=False, add_eos=True, max_len=None):
        ids = [self.stoi.get(tok, UNK_IDX) for tok in tokenize(text)]
        if max_len is not None:
            ids = ids[:max_len]
        if add_sos:
            ids = [SOS_IDX] + ids
        if add_eos:
            ids = ids + [EOS_IDX]
        return ids

    def decode(self, ids):
        words = []
        for i in ids:
            i = int(i)
            if i == EOS_IDX:
                break
            if i in (PAD_IDX, SOS_IDX):
                continue
            words.append(self.itos[i])
        return " ".join(words)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))


def build_vocabs(train_pairs, min_freq=MIN_FREQ):
    eng_vocab = Vocab.build([en for en, _ in train_pairs], min_freq)
    spa_vocab = Vocab.build([es for _, es in train_pairs], min_freq)
    return eng_vocab, spa_vocab


# side: 0 = en, 1 = es
def oov_rate(pairs, vocab, side):
    total = unk = 0
    for pair in pairs:
        toks = tokenize(pair[side])
        total += len(toks)
        unk += sum(1 for t in toks if t not in vocab.stoi)
    return 100.0 * unk / max(total, 1)


# pares codificados: src = palabras + <eos>, tgt = <sos> + palabras + <eos>
class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab, max_len=MAX_TRAIN_LEN):
        self.examples = [
            (src_vocab.encode(en, add_eos=True, max_len=max_len),
             tgt_vocab.encode(es, add_sos=True, add_eos=True, max_len=max_len))
            for en, es in pairs
        ]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

    def lengths(self):
        return [max(len(s), len(t)) for s, t in self.examples]


def pad_batch(seqs, pad_value=PAD_IDX):
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), pad_value, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def collate_scratch(batch):
    src, tgt = zip(*batch)
    return {
        "src": pad_batch(src),
        "src_len": torch.tensor([len(s) for s in src], dtype=torch.long),  # cpu: lo pide pack_padded_sequence
        "tgt": pad_batch(tgt),
    }


# agrupa por largo para menos padding; orden fijo por semilla+epoca para reanudar igual
class BucketBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, shuffle=True, bucket_mult=50, seed=SEED):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.bucket_mult = bucket_mult
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _batches(self):
        idx = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(idx)
        chunk = self.batch_size * self.bucket_mult
        batches = []
        for i in range(0, len(idx), chunk):
            block = sorted(idx[i:i + chunk], key=lambda j: self.lengths[j])
            batches += [block[k:k + self.batch_size] for k in range(0, len(block), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        chunk = self.batch_size * self.bucket_mult
        n = len(self.lengths)
        return sum(math.ceil(min(chunk, n - i) / self.batch_size) for i in range(0, n, chunk))


def make_loader(dataset, batch_size, shuffle, collate_fn=collate_scratch, lengths=None,
                num_workers=2):
    lengths = lengths if lengths is not None else dataset.lengths()
    sampler = BucketBatchSampler(lengths, batch_size, shuffle=shuffle)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())
