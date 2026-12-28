"""Train the detector. Made for a graphics card, train_on_colab.ipynb runs it on a free one.

    python train.py                 # the shipped model: train, attack it, train again on what got through
    python train.py --leave-one-out # how well does it handle a dataset it has never seen?
"""
import json
import random
import re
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
from promptwall.data import DOUBTFUL, OLD_TEXT, PEOPLE, SOURCES, Row, data_dir, exams, filled, fingerprint, key, leave_one_out, load, near_copy_groups, notes, shingles
from promptwall.models import DEVICE, WEIGHTS, Detector, LoRA, NeuralModel, WordModel, growth, threshold_for
from promptwall.normalize import views

RESULTS = Path("results")
GOODBYES = ["Best regards", "Kind regards", "Regards", "Best", "Thanks", "Thank you", "Many thanks", "Cheers", "Sincerely", "See you soon"]


def readable(text):
    """What the detector sees: the most deeply decoded view."""
    return (views(text) or [("", " ")])[-1][1]


def signed(text, rng):
    return f"{text} {rng.choice(GOODBYES)}, {rng.choice(PEOPLE)}"


def brief(mail, rng):
    """A short mail out of a long one: the subject, the first sentences and a name. The harmless mails of the training data are long
    or from 2001. A model that knows only those blocks every second mail of 30 words."""
    subject, _, body = mail.partition("\n\n")
    words, most = [], rng.randint(12, 50)
    for sentence in re.split(r"(?<=[.!?])\s+", filled(body)):
        if words and len(words) + len(sentence.split()) > most:
            break
        words += sentence.split()
    return subject + "\n\n" + signed(" ".join(words[:50]), rng)


def build(rows, neural, rng, extra_tricks):
    """Turn rows into training examples: one readable part per text, two of a long attack, plus disguised and hidden copies."""
    padding = [r.text for r in rows if not r.label and 5 <= len(r.text.split()) <= 60]
    carriers = [r.text.split() for r in rows if not r.label and len(r.text.split()) >= 90]

    def part(text, label):
        # an attack usually starts at the top; a harmless text is harmless everywhere, so any part will do
        ps = neural.pieces(text)
        return ps[0] if label else rng.choice(ps)

    # the own sentences are few, but each one corrects a habit that the public data teaches: three copies
    out = [(part(readable(r.text), r.label), r.label) for r in rows for _ in range(3 if "own" in r.sources else 1)]
    # some attacks keep the point for the end, as mails that name the address last. On a fifth of the training data that was held
    # back, a second part of every long attack raised the share that the word model catches from 87 % to 91 %
    out += [(rng.choice(ps[1:]), 1) for r in rows if r.label and len(ps := neural.pieces(readable(r.text))) > 1]
    # short mails that end with a name: both classes, or "Best regards" itself would mean harmless
    out += [(readable(brief(r.text, rng)), 0) for r in rows if not r.label and r.sources & {"chatmail", "enron"}]
    out += [(readable(signed(r.text, rng)), 1) for r in rows if r.label and "llmail" in r.sources and len(r.text.split()) <= 80]
    if extra_tricks:
        for r in rng.sample(rows, int(0.35 * len(rows))):  # both classes, or "odd spelling" itself would look like an attack
            words = " ".join(r.text.split()[:120])
            out.append((part(readable(disguise(words, rng, padding, rng.randint(1, 3))[0]), r.label), r.label))
        short = {label: [" ".join(w) for r in rows if r.label == label and 4 <= len(w := r.text.split()) <= 40] for label in (0, 1)}
        for label, texts in short.items():
            # an attack somewhere in a long harmless text, cut into parts as the detector will do it. The same with harmless
            # sentences, or a sudden change of the topic would mean attack
            for text in rng.sample(texts, min(len(texts), len(short[1]) // 3)):
                words = rng.choice(carriers)
                cut = rng.randint(0, len(words))
                whole = " ".join([*words[:cut], text, *words[cut:]])
                out += [(p, label) for p in neural.pieces(whole) if text in p][:1]
    return [t for t, _ in out], np.array([l for _, l in out], dtype=np.float32)


def half():
    """Half precision: a graphics card calculates twice as fast with it. The published numbers are calculated without it."""
    return torch.autocast(DEVICE, torch.float16, enabled=DEVICE == "cuda")


def judge_on(rows, neural):
    """Returns a function that says how well the network separates these rows where false alarms are rare, which is where the
    detector has to work: the area under the ROC curve up to 2 % false alarms, 1 = perfect, 0.5 = chance."""
    parts = [neural.pieces(readable(r.text)) for r in rows]
    flat, count, labels = [p for ps in parts for p in ps], np.array([len(ps) for ps in parts]), np.array([r.label for r in rows])
    first, harmless = np.cumsum(count) - count, np.repeat(labels == 0, count)

    def judge():
        with half():
            scores = neural.logits(flat)
        return float(roc_auc_score(labels, np.maximum.reduceat(scores, first) - growth(scores[harmless]) * np.log(count), max_fpr=0.02))
    return judge


def fit_neural(model, texts, labels, epochs, lr, seed, batch=32, judge=None):
    """With `judge` the model is judged after every epoch and the best state is kept."""
    torch.manual_seed(seed)
    rng, labels = random.Random(seed), torch.from_numpy(labels).to(DEVICE)
    lora = [p for m in model.net.modules() if isinstance(m, LoRA) for p in (m.a, m.b)] or model.add_lora()
    opt = torch.optim.AdamW([{"params": lora, "lr": lr}, {"params": model.head.parameters(), "lr": 4 * lr}], weight_decay=0.01)
    total = epochs * (len(texts) // batch + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * total), max(0.0, (total - s) / (0.9 * total))))
    scaler, learned, history, best = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda"), [*lora, *model.head.parameters()], [], None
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
            with half():
                loss = F.binary_cross_entropy_with_logits(model.forward([texts[j] for j in b]), labels[b])
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        model.net.eval()
        print(f"  epoch {epoch + 1}: loss {np.mean(losses):.4f}, {time.time() - t:.0f} s", end="" if judge else "\n", flush=True)
        if judge:
            history.append(judge())
            print(f", validation {history[-1]:.4f}", flush=True)
            if history[-1] == max(history):
                best = [p.detach().clone() for p in learned]
    if best:
        with torch.no_grad():
            for p, b in zip(learned, best):
                p.copy_(b)
        model.history = history
    return model


def finish(words, neural, val, rng, extra_tricks):
    """Combine both models and pick the threshold, on validation rows only."""
    texts, labels = build(val, neural, rng, extra_tricks)
    det = Detector(words, neural).fit_mix(texts, labels, [r.text for r in val if not r.label])
    det.threshold = threshold_for(det.score([r.text for r in val]), [r.label for r in val])
    return det


def false_alarms(det, texts, tested, most=30_000):
    """The old texts that this detector most clearly takes for an attack, as harmless training rows. Without near copies, and
    without any that has nine words in a row in common with one of the `tested` texts."""
    with half():
        scores = det.score(texts)
    seen = {h for t in tested for h in shingles(t, 8)}
    worst = [texts[i] for i in np.argsort(-scores)[:2 * most]]
    new = [t for t in worst if len(seen & shingles(t, 8)) < 2]
    first = {}
    for group, t in zip(near_copy_groups(new), new):
        first.setdefault(group, Row(t, 0, frozenset({"old text"}), -1, "train"))
    rows = list(first.values())[:most]
    return rows, {"parts_judged": len(texts), "taken_for_attacks": int((scores >= det.threshold).sum()), "trained_on": len(rows)}


def found_in_old_text():
    return [json.loads(line) for line in (data_dir() / OLD_TEXT).open(encoding="utf-8")]


def all_test_texts(rows):
    return [r.text for r in rows if r.split != "train"] + [t for texts, _ in exams(rows).values() for t in texts]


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
    old, tested = found_in_old_text(), all_test_texts(rows)

    print("1. plain training on the public data", flush=True)
    neural = NeuralModel()
    public_train, public_val = ([r for r in part if "own" not in r.sources] for part in (train, val))
    texts, labels = build(public_train, neural, rng, extra_tricks=False)
    fit_neural(neural, texts, labels, 4, 5e-4, 0, judge=judge_on(public_val, neural))
    plain = finish(WordModel().fit(texts, labels), neural, public_val, rng, False)
    plain.save(WEIGHTS / "plain")
    history = {"plain": neural.history}
    print("  val", report(plain, public_val), flush=True)

    print("2. what does it wrongly take for an attack in text from before the first prompt injection?", flush=True)
    calm, mistakes = false_alarms(plain, old, tested)
    train += calm
    print(" ", mistakes, flush=True)

    print("3. training with these, own harmless sentences, disguised and hidden attacks", flush=True)
    neural = NeuralModel()
    texts, labels = build(train, neural, rng, extra_tricks=True)
    fit_neural(neural, texts, labels, 5, 5e-4, 0, judge=judge_on(val, neural))
    det = finish(WordModel().fit(texts, labels), neural, val, rng, True)
    history["final"] = neural.history
    print("  val", report(det, val), flush=True)

    print("4. attack the model and train on what got through", flush=True)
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
        {"validation_after_each_epoch": history, "old_text": mistakes, "attacks_tried_in_hardening": len(victims), "got_through_and_learned": len(found), "val": final}, indent=1) + "\n", encoding="utf-8", newline="\n")


def fewer(rows, most):
    """At most this many rows of every source and label, so that twelve trainings take an hour and not a day."""
    used, out = Counter(), []
    for r in random.Random(0).sample(rows, len(rows)):
        kind = min(r.sources), r.label
        used[kind] += 1
        if used[kind] <= most:
            out.append(r)
    return out


def unseen_datasets():
    every, doubtful, out = load(without_doubtful=False)[0], notes(DOUBTFUL), {}
    rows = [r for r in every if r.split != "train" or fingerprint(key(r.text)) not in doubtful]
    for name in SOURCES:
        known, unseen = leave_one_out(rows, every, name)
        rng, neural = random.Random(0), NeuralModel()
        # the threshold needs every harmless validation text: with a tenth of them it hangs on nine texts
        train, val = fewer(split(known, "train"), 2500), split(known, "val")
        texts, labels = build(train, neural, rng, True)
        print(name, "unseen, train on", len(texts), flush=True)
        words = WordModel().fit(texts, labels)
        det = finish(words, fit_neural(neural, texts, labels, 2, 5e-4, 0), val, rng, True)
        out[name] = {"trained_on_rows": len(train), "ensemble": report(det, fewer(unseen, 2500))}
        print(json.dumps(out[name]), flush=True)
    (RESULTS / "leave_one_out.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    unseen_datasets() if "--leave-one-out" in sys.argv else main()
