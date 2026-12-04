import os
import random

import numpy as np
import torch

from .config import SEED
from .data import build_vocabs, check_audit, load_and_split
from .persistence import get_save_dir


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup(data_dir="data"):
    seed_everything()
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Dispositivo: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    save_dir = get_save_dir()
    print(f"Carpeta de checkpoints: {os.path.relpath(save_dir)}")

    spa_path = os.path.join(data_dir, "spa.txt")
    train_pairs, val_pairs, test_pairs, test_hash = load_and_split(spa_path)
    check_audit(train_pairs, val_pairs, test_pairs, test_hash, save_dir)

    # vocabularios solo con train para no filtrar info de val/test
    eng_vocab, spa_vocab = build_vocabs(train_pairs)
    eng_vocab.save(os.path.join(save_dir, "vocab_eng.json"))
    spa_vocab.save(os.path.join(save_dir, "vocab_spa.json"))
    print(f"Vocabulario EN: {len(eng_vocab):,} | ES: {len(spa_vocab):,}")

    return {
        "device": device, "save_dir": save_dir,
        "train_pairs": train_pairs, "val_pairs": val_pairs, "test_pairs": test_pairs,
        "test_hash": test_hash,
        "eng_vocab": eng_vocab, "spa_vocab": spa_vocab,
        "eng_word2idx": eng_vocab.stoi, "spa_word2idx": spa_vocab.stoi,
    }
