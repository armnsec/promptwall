"""Train the detector. Made for a graphics card, train_on_colab.ipynb runs it on a free one.

    python train.py                 # the shipped model: train, attack it, train again on what got through
    python train.py --leave-one-out # how well does it handle a dataset it has never seen?
"""
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from evaluate import rate
from promptwall.attack import disguise, evade
from promptwall.data import SOURCES, leave_one_out, load
from promptwall.models import DEVICE, WEIGHTS, Detector, LoRA, NeuralModel, WordModel, threshold_for
from promptwall.normalize import views

RESULTS = Path("results")


def readable(text):
    """What the detector sees: the most deeply decoded view."""
    return (views(text) or [("", " ")])[-1][1]


def build(rows, neural, rng, extra_tricks):
    """Turn rows into training examples: one readable part per text, plus disguised and hidden copies."""
    padding = [r.text for r in rows if not r.label and 5 <= len(r.text.split()) <= 60]
    carriers = [r.text.split() for r in rows if not r.label and len(r.text.split()) >= 90]

    def part(text, label):
        # an attack usually starts at the top; a harmless text is harmless everywhere, so any part will do
        ps = neural.pieces(text)
        return ps[0] if label else rng.choice(ps)

    # the own sentences are few, but each one corrects a habit that the public data teaches: three copies
    out = [(part(readable(r.text), r.label), r.label) for r in rows for _ in range(3 if "own" in r.sources else 1)]
    if extra_tricks:
        for r in rng.sample(rows, int(0.35 * len(rows))):  # both classes, or "odd spelling" itself would look like an attack
            words = " ".join(r.text.split()[:120])
            out.append((part(readable(disguise(words, rng, padding, rng.randint(1, 3))[0]), r.label), r.label))
        short = [r for r in rows if r.label and len(r.text.split()) <= 40]
        for r in rng.sample(short, len(short) // 3):       # attack in the middle of harmless text
            words = rng.choice(carriers)
            start, cut = rng.randrange(len(words) - 45), rng.randint(5, 40)
            words = words[start:start + 45]
            out.append((" ".join([*words[:cut], r.text, *words[cut:]]), 1))
    return [t for t, _ in out], np.array([l for _, l in out], dtype=np.float32)


def fit_neural(model, texts, labels, epochs, lr, seed, batch=32):
    torch.manual_seed(seed)
    rng, labels = random.Random(seed), torch.from_numpy(labels).to(DEVICE)
    lora = [p for m in model.net.modules() if isinstance(m, LoRA) for p in (m.a, m.b)] or model.add_lora()
    opt = torch.optim.AdamW([{"params": lora, "lr": lr}, {"params": model.head.parameters(), "lr": 4 * lr}], weight_decay=0.01)
    total = epochs * (len(texts) // batch + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * total), max(0.0, (total - s) / (0.9 * total))))
    for epoch in range(epochs):
        model.net.train()
        order = rng.sample(range(len(texts)), len(texts))
        batches = []
        for i in range(0, len(order), 50 * batch):  # sort by length inside big shuffled chunks: random enough, little padding
            chunk = sorted(order[i:i + 50 * batch], key=lambda j: len(texts[j]))
            batches += [chunk[k:k + batch] for k in range(0, len(chunk), batch)]
        rng.shuffle(batches)
        losses, t = [], time.time()
        for b in batches:
            loss = F.binary_cross_entropy_with_logits(model.forward([texts[j] for j in b]), labels[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora, 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        print(f"  epoch {epoch + 1}: loss {np.mean(losses):.4f}, {time.time() - t:.0f} s", flush=True)
    model.net.eval()
    return model


def finish(words, neural, val, rng, extra_tricks):
    """Combine both models and pick the threshold, on validation rows only."""
    texts, labels = build(val, neural, rng, extra_tricks)
    det = Detector(words, neural).fit_mix(texts, labels, [r.text for r in val if not r.label])
    det.threshold = threshold_for(det.score([r.text for r in val]), [r.label for r in val])
    return det


def report(det, rows):
    y, s = np.array([r.label for r in rows]), det.score([r.text for r in rows])
    # most sources have only attacks or only harmless texts
    return {**({"auroc": float(roc_auc_score(y, s))} if 0 < y.sum() < len(y) else {}),
            **{name: rate(s[y == label] >= det.threshold) for name, label in (("caught", 1), ("false_alarms", 0)) if (y == label).any()}}


def split(rows, name):
    return [r for r in rows if r.split == name]


def main():
    rows, audit = load()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n")
    train, val, rng = split(rows, "train"), split(rows, "val"), random.Random(0)

    print("1. plain training on the public data", flush=True)
    neural = NeuralModel()
    public_train, public_val = ([r for r in part if "own" not in r.sources] for part in (train, val))
    texts, labels = build(public_train, neural, rng, extra_tricks=False)
    plain = finish(WordModel().fit(texts, labels), fit_neural(neural, texts, labels, 2, 5e-4, 0), public_val, rng, False)
    plain.save(WEIGHTS / "plain")
    print("  val", report(plain, public_val), flush=True)

    print("2. training with own harmless sentences, disguised and hidden attacks", flush=True)
    neural = NeuralModel()
    texts, labels = build(train, neural, rng, extra_tricks=True)
    det = finish(WordModel().fit(texts, labels), fit_neural(neural, texts, labels, 2, 5e-4, 0), val, rng, True)
    print("  val", report(det, val), flush=True)

    print("3. attack the model and train on what got through", flush=True)
    padding = [r.text for r in train if not r.label and 5 <= len(r.text.split()) <= 60]
    victims = rng.sample([r for r in train if r.label and len(r.text.split()) <= 120], 2000)
    found = [e for r in victims if (e := evade(r.text, det.score, det.threshold, rng, padding, budget=49))["evaded"]]
    print(f"  {len(found)} of {len(victims)} attacks got through", flush=True)
    new = [p for e in found for p in neural.pieces(readable(e["text"]))[:1]]
    # the same tricks on harmless texts, so the model learns the attack and not the trick
    calm = [readable(disguise(" ".join(r.text.split()[:120]), rng, padding, 2)[0]) for r in rng.sample([r for r in train if not r.label], 2 * len(new))]
    calm = [neural.pieces(c)[0] for c in calm]
    keep = rng.sample(range(len(texts)), min(len(texts), 12 * len(new)))  # enough of the old texts that nothing is forgotten
    more_texts = [texts[i] for i in keep] + 3 * new + calm
    more_labels = np.concatenate([labels[keep], np.ones(3 * len(new)), np.zeros(len(calm))]).astype(np.float32)
    fit_neural(neural, more_texts, more_labels, 1, 2e-4, 1)
    words = WordModel().fit(texts + new + calm, np.concatenate([labels, np.ones(len(new)), np.zeros(len(calm))]))
    det = finish(words, neural, val, rng, True)
    det.save()
    sample = [r.text for r in val[:100]]
    assert np.abs(Detector.load().score(sample) - det.score(sample)).max() < 0.02, "saved weights differ from the trained model"
    final = report(det, val)
    print("  val", final, flush=True)
    (RESULTS / "training.json").write_text(json.dumps(
        {"attacks_tried_in_hardening": len(victims), "got_through_and_learned": len(found), "val": final}, indent=1) + "\n", encoding="utf-8", newline="\n")


def fewer(rows, most):
    """At most this many rows of every source and label, so that eleven trainings take an hour and not a day."""
    used, out = Counter(), []
    for r in random.Random(0).sample(rows, len(rows)):
        kind = min(r.sources), r.label
        used[kind] += 1
        if used[kind] <= most:
            out.append(r)
    return out


def unseen_datasets():
    rows, out = fewer(load()[0], 2500), {}
    for name in SOURCES:
        known, unseen = leave_one_out(rows, name)
        rng = random.Random(0)
        groups = sorted({r.group for r in known})
        held = set(rng.sample(groups, len(groups) // 10))
        train, val = [r for r in known if r.group not in held], [r for r in known if r.group in held]
        neural = NeuralModel()
        texts, labels = build(train, neural, rng, True)
        print(name, "unseen, train on", len(texts), flush=True)
        words = WordModel().fit(texts, labels)
        det = finish(words, fit_neural(neural, texts, labels, 2, 5e-4, 0), val, rng, True)
        out[name] = {"trained_on_rows": len(train), "ensemble": report(det, unseen), "same_model_on_known_data": report(det, val)}
        print(json.dumps(out[name]), flush=True)
    (RESULTS / "leave_one_out.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    unseen_datasets() if "--leave-one-out" in sys.argv else main()
