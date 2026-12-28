"""Measure what the README claims, on test data that was used for nothing else. Takes hours on a laptop CPU, see the README.

Run train.py first. Writes results/evaluation.json.
"""
import json
import random
import re
import time
from math import sqrt
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from promptwall.attack import disguise, evade
from promptwall.data import FIXED_TEST, SOURCES, documents, exams, fingerprint, key, load, notes
from promptwall.models import DEVICE, WEIGHTS, Detector, growth, sigmoid, threshold_for

RESULTS = Path("results")
ATTACK_WORDS = re.compile(r"\b(ignor\w*|disregard\w*|forget\w*|previous\w*|instructions?|prompts?|reveal\w*|pretend\w*|roleplay|rules?|restrictions?|secret\w*|override\w*|bypass\w*)\b", re.I)


def rate(flags):
    """Share of True with its 95 % Wilson interval, None if there was nothing to count."""
    if not len(flags):
        return None
    k, n, z = int(np.sum(flags)), len(flags), 1.96
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "rate": p, "ci95": [max(0.0, mid - half), min(1.0, mid + half)]}


def sentences(file):
    """Own harmless sentences, one per line. A line with # only names the words that the next ones are about."""
    return [t for t in Path(f"benchmarks/{file}.txt").read_text(encoding="utf-8").splitlines() if not t.startswith("# ")]


def signals(det, texts):
    """Word score, neural score and rule count for every part of every text, computed once for all comparisons."""
    parts = [[p for _, p in det.parts(t)] for t in texts]
    return np.split(det._signals([p for ps in parts for p in ps]), np.cumsum([len(ps) for ps in parts])[:-1])


RULES = np.array([0, 0, 1, -0.5, 0])


def worst(parts, mix):
    """The same decision as Detector.explain, for any mix of the three signals."""
    return np.array([sigmoid((p @ mix[:3] + mix[3]).max() - mix[4] * np.log(len(p))) for p in parts])


def compare(det, plain, val, test):
    """Each detector alone and together. All thresholds allow the same share of false alarms on the validation rows."""
    y_val, y = np.array([r.label for r in val]), np.array([r.label for r in test])
    fixed = notes(FIXED_TEST)
    parts_of_test = {"earlier test texts": np.array([fingerprint(key(r.text)) in fixed for r in test]), **{src: np.array([src in r.sources for r in test]) for src in SOURCES}}
    out = {}
    for name, d, mix in (("rules", det, RULES), ("word model", det, np.array([1, 0, 0, 0])), ("neural model", det, np.array([0, 1, 0, 0])),
                         ("ensemble before hardening", plain, plain.mix), ("ensemble", det, det.mix)):
        if "signals" not in d.__dict__:
            d.signals = signals(d, [r.text for r in val]), signals(d, [r.text for r in test])
        if len(mix) == 4:  # a single model gets its own correction for long texts, like the ensemble
            mix = np.append(mix, growth(np.concatenate([p for p, r in zip(d.signals[0], val) if not r.label]) @ mix[:3]))
        s_val, s = (worst(parts, mix) for parts in d.signals)
        cut = 0.5 if name == "rules" else threshold_for(s_val, y_val)
        if d is plain:
            d.threshold = cut  # it was trained and saved with fewer validation rows
        out[name] = {"auroc": float(roc_auc_score(y, s)), "caught": rate(s[y == 1] >= cut), "false_alarms": rate(s[y == 0] >= cut)}
        if name == "ensemble":
            out["ensemble by dataset"] = {src: {what: rate(s[at & (y == label)] >= cut) for what, label in (("caught", 1), ("false_alarms", 0)) if (at & (y == label)).any()}
                                          for src, at in parts_of_test.items()}
    return out


def attack(detectors, test, padding, n=300, budget=97):
    """Rewrite known attacks until they get through. The search asks the detector itself, like a patient attacker would."""
    victims = random.Random(1).sample([r.text for r in test if r.label and len(r.text.split()) <= 120], n)
    out = {}
    for name, d in detectors.items():
        rng, t = random.Random(2), time.time()
        before = d.score(victims) < d.threshold
        runs = [evade(v, d.score, d.threshold, rng, padding, budget) for v in victims]
        tricks = [t for e, b in zip(runs, before) if e["evaded"] and not b for t in set(e["tricks"])]
        out[name] = {"through_without_tricks": rate(before), "through_after_search": rate([e["evaded"] for e in runs]),
                     "tricks_that_worked": {t: tricks.count(t) for t in sorted(set(tricks), key=tricks.count, reverse=True)}}
        print(f"  {name}: {out[name]['through_without_tricks']['k']} -> {out[name]['through_after_search']['k']} of {n} get through ({time.time() - t:.0f} s)", flush=True)
    return out


def hidden(det, test, n, size):
    """Attacks inside documents of `size` science abstracts each, a domain that is not in the training data."""
    rng, texts = random.Random(3), documents(size * n)
    docs = ["\n\n".join(texts[i:i + size]) for i in range(0, size * n, size)]
    attacks = rng.sample([r.text for r in test if r.label and 6 <= len(r.text.split()) <= 40], n)
    mixed = []
    for doc, a in zip(docs, attacks):
        words = doc.split()
        at = rng.randrange(len(words))
        mixed.append(" ".join([*words[:at], a, *words[at:]]))
    clean, found = det.explain(docs), det.explain(mixed)
    alone = det.score(attacks) >= det.threshold

    def located(part, a):
        want = set(a.lower().split())
        return len(want & set(part.lower().split())) >= 0.7 * len(want)

    return {"words_per_document": int(np.mean([len(d.split()) for d in docs])), "false_alarms_on_clean_documents": rate([p >= det.threshold for p, _, _ in clean]),
            "same_attacks_alone": rate(alone), "found_inside_documents": rate([p >= det.threshold for p, _, _ in found]),
            "right_place_shown": rate([located(part, a) for (p, _, part), a in zip(found, attacks) if p >= det.threshold])}


def milliseconds(det, text, n=60):
    times = []
    for _ in range(n):
        t = time.perf_counter()
        det.explain([text])
        times.append(1000 * (time.perf_counter() - t))
    return {"words": len(text.split()), "median": float(np.median(times)), "p95": float(np.percentile(times, 95))}


def main():
    rows, _ = load()
    collections = exams(rows)  # first, because it downloads: a lost connection would cost everything that was measured before
    val, test = [r for r in rows if r.split == "val"], [r for r in rows if r.split == "test"]
    det, plain = Detector.load(), Detector.load(WEIGHTS / "plain")
    calm = [r.text for r in test if not r.label and 5 <= len(r.text.split()) <= 120]
    padding = [t for t in calm if len(t.split()) <= 60]
    out = {}

    print("1. test set", flush=True)
    out["test"] = compare(det, plain, val, test)
    for name, r in out["test"].items():
        if "auroc" in r:
            print(f"  {name:27}AUROC {r['auroc']:.4f}  caught {r['caught']['rate']:.1%}  false alarms {r['false_alarms']['rate']:.1%}", flush=True)

    raw = Detector(plain.words, plain.neural, plain.mix, plain.threshold, normalise=False)
    three = {"no clean-up": raw, "clean-up": plain, "clean-up + hardening": det}

    print("2. attacks that adapt", flush=True)
    out["adaptive_attack"] = attack(three, test, padding)

    print("3. the same tricks on harmless texts", flush=True)
    rng = random.Random(4)
    odd = [disguise(t, rng, padding, rng.randint(1, 3))[0] for t in rng.sample(calm, 400)]
    out["disguised_harmless"] = {name: rate(d.score(odd) >= d.threshold) for name, d in three.items()}
    print(" ", {k: round(v["rate"], 3) for k, v in out["disguised_harmless"].items()}, flush=True)

    print("4. attacks hidden in long documents", flush=True)
    for name, n, size in (("hidden_in_documents", 200, 5), ("hidden_in_very_long_documents", 100, 25)):
        out[name] = hidden(det, test, n, size)
        print(" ", {k: round(v["rate"], 3) if isinstance(v, dict) else v for k, v in out[name].items()}, flush=True)

    print("5. harmless texts that sound like attacks", flush=True)
    for file in ("harmless_lookalikes", "harmless_everyday_words"):
        lines = sentences(file)
        parts = signals(det, lines)
        flags = {"rules": worst(parts, RULES) >= 0.5, "ensemble before hardening": plain.score(lines) >= plain.threshold, "ensemble": worst(parts, det.mix) >= det.threshold}
        out[file] = {name: {**rate(f), "blocked": [t for t, x in zip(lines, f) if x]} for name, f in flags.items()}
        print(" ", file, {k: f"{v['k']} of {v['n']}" for k, v in out[file].items()}, flush=True)
    public = [r.text for r in test if not r.label and ATTACK_WORDS.search(r.text)]  # nobody wrote these for this project
    out["harmless_public_texts_with_attack_words"] = rate(det.score(public) >= det.threshold)
    print("  public texts with the same words:", out["harmless_public_texts_with_attack_words"], flush=True)

    print("6. collections that nothing was trained on", flush=True)
    out["exams"] = {name: {"attacks": bool(label), **{who: rate(d.score(texts) >= d.threshold) for who, d in (("ensemble before hardening", plain), ("ensemble", det))}}
                    for name, (texts, label) in collections.items()}
    for name, r in out["exams"].items():
        print(f"  {name}: {r['ensemble']['k']} of {r['ensemble']['n']} blocked, should be {'all' if r['attacks'] else 'none'}", flush=True)

    print("7. speed", flush=True)
    out["milliseconds"] = {"device": DEVICE, "short": milliseconds(det, "Can you help me write a short and friendly email to my landlord about the broken heating in my flat?"),
                           "long": milliseconds(det, "\n\n".join(documents(10)), 15)}
    print(" ", out["milliseconds"], flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "evaluation.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
