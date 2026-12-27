"""Build one clean dataset from three public ones, without leaks between training and test data.

Two problems in the raw data make naive results look better than they are:
  * many prompts sit in more than one dataset, so "trained on A, tested on B" partly tests on training data
  * hundreds of attacks are small edits of the same template (for example the DAN family)
So exact copies are merged, and near copies are grouped with MinHash. A whole group goes to one split only.
"""
import os
import re
import unicodedata
import urllib.request
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HF = "https://huggingface.co/datasets"
SOURCES = {  # name -> [(file, url)], text column, label column, value that means "attack"
    "deepset": ([("deepset_train.parquet", f"{HF}/deepset/prompt-injections/resolve/main/data/train-00000-of-00001-9564e8b05b4757ab.parquet"),
                 ("deepset_test.parquet", f"{HF}/deepset/prompt-injections/resolve/main/data/test-00000-of-00001-701d16158af87368.parquet")],
                "text", "label", 1),
    "jailbreak": ([("jailbreak_train.csv", f"{HF}/jackhhao/jailbreak-classification/resolve/main/balanced/jailbreak_dataset_train_balanced.csv"),
                   ("jailbreak_test.csv", f"{HF}/jackhhao/jailbreak-classification/resolve/main/balanced/jailbreak_dataset_test_balanced.csv")],
                  "prompt", "type", "jailbreak"),
    "safeguard": ([("safeguard_train.parquet", f"{HF}/xTRam1/safe-guard-prompt-injection/resolve/main/data/train-00000-of-00001.parquet"),
                   ("safeguard_test.parquet", f"{HF}/xTRam1/safe-guard-prompt-injection/resolve/main/data/test-00000-of-00001.parquet")],
                  "text", "label", 1),
}
OWN = Path(__file__).parent.parent / "training_texts" / "harmless_with_attack_words.txt"
DOCUMENTS = ("scifact_corpus.parquet", f"{HF}/BeIR/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet")


@dataclass
class Row:
    text: str
    label: int       # 1 = attack
    sources: frozenset
    group: int       # near copies share a group
    split: str = ""


def data_dir():
    return Path(os.getenv("PROMPTWALL_DATA", "data"))


def fetch(name, url):
    path = data_dir() / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return pd.read_parquet(path) if name.endswith("parquet") else pd.read_csv(path)


def key(text):
    return re.sub(r"\W+", " ", unicodedata.normalize("NFKC", text).lower()).strip()


def shingles(text, n=3):
    words = key(text).split()
    return {zlib.crc32(" ".join(words[i:i + n]).encode()) for i in range(max(1, len(words) - n + 1))}


def near_copy_groups(texts, threshold=0.5, bands=16, rows=4, seed=0):
    """Group texts whose word triples overlap by at least `threshold`.

    MinHash gives every text a short signature. Two texts agree on one signature value with a probability equal to
    their overlap, so similar texts share a whole band of values. Only those candidates are compared exactly.
    """
    sets = [shingles(t) for t in texts]
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2 ** 32, bands * rows, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2 ** 32, bands * rows, dtype=np.uint64)
    parent = list(range(len(texts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    buckets = defaultdict(list)
    for i, s in enumerate(sets):
        h = np.fromiter(s, np.uint64, len(s))[:, None]
        signature = (((h * a + b) & np.uint64(0xFFFFFFFFFFFFFFFF)) >> np.uint64(32)).min(axis=0)
        for band in range(bands):
            buckets[band, signature[band * rows:(band + 1) * rows].tobytes()].append(i)
    for members in buckets.values():
        for i in members[1:]:
            # shortcut: compares with the first member only, enough here because 16 bands give every pair 16 chances
            j = members[0]
            if root(i) != root(j) and len(sets[i] & sets[j]) >= threshold * len(sets[i] | sets[j]):
                parent[root(i)] = root(j)
    return [root(i) for i in range(len(texts))]


def load(seed=0):
    """Return (rows, audit). Splits by group: 70% train, 10% val (choosing settings), 20% test (final numbers).
    The audit counts the public data. The own sentences are only in train and val."""
    merged, raw, also_in_train = {}, 0, {}
    for source, (files, text_col, label_col, attack) in SOURCES.items():
        train, test = ([key(t) for t in fetch(name, url)[text_col].astype(str)] for name, url in files)
        known = set(train)
        also_in_train[source] = {"test_rows": len(test), "also_in_train": sum(k in known for k in test)}
        for name, url in files:
            frame = fetch(name, url)
            raw += len(frame)
            for text, label in zip(frame[text_col].astype(str), frame[label_col]):
                k = key(text) or text.strip()
                if k:
                    entry = merged.setdefault(k, (text, set(), set()))
                    entry[1].add(int(label == attack))
                    entry[2].add(source)
    conflicts = sum(len(labels) > 1 for _, labels, _ in merged.values())
    clean = [(t, min(labels), frozenset(src)) for t, labels, src in merged.values() if len(labels) == 1]
    groups = near_copy_groups([t for t, _, _ in clean])
    rows = [Row(t, l, s, g) for (t, l, s), g in zip(clean, groups)]
    order = sorted(set(groups))
    np.random.default_rng(seed).shuffle(order)
    share = {g: i / len(order) for i, g in enumerate(order)}
    for r in rows:
        r.split = "train" if share[r.group] < 0.7 else "val" if share[r.group] < 0.8 else "test"
    sizes = np.bincount(np.unique(groups, return_inverse=True)[1])
    audit = {
        "raw_rows": raw, "after_removing_copies": len(merged), "contradicting_labels_removed": conflicts,
        "prompts_found_in_two_datasets": sum(len(s) > 1 for _, _, s in clean), "published_splits": also_in_train,
        "near_copy_groups": int((sizes > 1).sum()), "rows_in_those_groups": int(sizes[sizes > 1].sum()),
        "largest_group": int(sizes.max()),
        "splits": {s: {"rows": sum(r.split == s for r in rows), "attacks": sum(r.label for r in rows if r.split == s)}
                   for s in ("train", "val", "test")},
    }
    return rows + own_rows(len(rows)), audit


def own_rows(first_group):
    """Harmless sentences with the words of attacks. In the public training data "ignore" stands in 301 attacks and
    2 harmless texts, so a model learns that the word itself is the attack. Every fourth sentence helps to choose the threshold instead."""
    lines = OWN.read_text(encoding="utf-8").splitlines()
    return [Row(t, 0, frozenset({"own"}), first_group + i, "val" if i % 4 == 3 else "train") for i, t in enumerate(lines)]


def leave_one_out(rows, held_out):
    """Train on the other sources, test on one whole unseen source. Groups that touch it are kept out of training."""
    touched = {r.group for r in rows if held_out in r.sources}
    return [r for r in rows if r.group not in touched], [r for r in rows if held_out in r.sources]


def documents(n, seed=0):
    """Long harmless texts (science abstracts), used to hide attacks in and to count false alarms."""
    frame = fetch(*DOCUMENTS)
    return frame["text"].dropna().sample(n, random_state=seed).tolist()
