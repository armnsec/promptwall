"""Read 5 GB of text that is older than prompt injection and keep the parts that look most like an attack. Run it before train.py.

The harmless texts of the public datasets are a small sample of what people write. Web pages from April 2019 (C4) and forum posts from
before June 2021 (Stack Exchange) are a far larger one, and nobody has to label them: prompt injection was first described in 2022,
so whatever a detector blocks here is a false alarm. train.py lets its first model judge the parts that this script keeps,
and trains the next one on the worst mistakes.

The texts are streamed and not stored. A word list that is learned from the training data decides which parts are kept.
About 10 minutes on two processor cores.

    python old_text.py          # writes data/old_text.jsonl and results/old_text.json
    python old_text.py --effect # after train.py: did it help? Writes results/old_text_effect.json
"""
import json
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from http.client import HTTPException
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from evaluate import rate
from promptwall.data import FORUM_2021, HF, OLD_TEXT, WEB_2019, Row, data_dir, exams, load, old_text, packed_lines
from promptwall.models import WEIGHTS, Detector, NeuralModel, WordModel
from train import all_test_texts, build, false_alarms, finish, fit_neural, found_in_old_text, judge_on, report, split

# not read here, because evaluate.py tests on them: the validation part of C4 and the site superuser.com
SITES = """askubuntu.com serverfault.com unix wordpress apple english scifi gaming rpg worldbuilding android academia travel money crypto law puzzling""".split()
FILES = [f"{HF}/allenai/c4/resolve/main/en/c4-train.{n:05}-of-01024.json.gz" for n in range(5)] + [
    f"{HF}/flax-sentence-embeddings/stackexchange_title_body_jsonl/resolve/main/{s if '.' in s else f'{s}.stackexchange.com'}.jsonl.gz" for s in SITES]
SMALL_LETTERS = bytes(c + 32 if 65 <= c <= 90 else c if 97 <= c <= 122 else 32 for c in range(256))  # everything else becomes a space


def word_list(rows):
    """{word: how much it speaks for an attack}, learned from the training rows."""
    count = CountVectorizer(binary=True, min_df=30, token_pattern="[a-z]{2,}")
    x = count.fit_transform(r.text[:3000] for r in rows)
    model = LogisticRegression(C=0.3, max_iter=300, class_weight="balanced").fit(x, [r.label for r in rows])
    return {w.encode(): float(c) for w, c in zip(count.get_feature_names_out(), model.coef_[0])}


def worst_part(text, words, size=100):
    """(how much it looks like an attack, the 100 words that do so most)"""
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    value = np.array([words.get(text[a:b].lower().strip(".,;:!?()[]\"'“”’").encode(), 0.0) for a, b in spans])
    if len(spans) <= size:
        return float(value.sum()), text
    total = np.append(0, value.cumsum())
    at = int((total[size:] - total[:-size]).argmax())
    return float(total[at + size] - total[at]), text[spans[at][0]:spans[at + size - 1][1]]


def search(url, words, share=0.05, first=2000):
    """[(how much it looks like an attack, text)] with the worst part of every twentieth text of a file, number of texts, bytes read."""
    speak = {w: c for w, c in words.items() if c > 0.3}
    names, seen, found, size, limit = frozenset(speak), [], [], 0, None
    for line in packed_lines(url):
        size += len(line)
        seen.append(sum(map(speak.__getitem__, names.intersection(line.replace(b"\\n", b" ").translate(SMALL_LETTERS).split()))))
        if len(seen) == first:  # shortcut: these only show what a high value is, fine as long as a file has 10,000 texts or more
            limit = np.quantile(seen, 1 - share)
        elif limit is not None and seen[-1] > limit:
            found.append(worst_part(old_text(line), words))
    return found, len(seen), size


def patient_search(url, words, tries=4, pause=20):
    """Reads a file again from the start when the connection breaks: 5 GB are long enough for that to happen."""
    for attempt in range(1, tries + 1):
        try:
            return search(url, words)
        except (OSError, EOFError, HTTPException):
            if attempt == tries:
                raise
            time.sleep(pause)


def main():
    words = word_list(split(load()[0], "train"))
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(partial(patient_search, words=words), FILES))
    parts = sorted((p for found, _, _ in out for p in found), reverse=True)
    (data_dir() / OLD_TEXT).write_text("".join(json.dumps(text) + "\n" for _, text in parts), encoding="utf-8")
    read = {"files": len(FILES), "gigabytes": round(sum(size for *_, size in out) / 1e9, 2), "texts": sum(n for _, n, _ in out), "parts_that_look_like_attacks": len(parts)}
    Path("results/old_text.json").write_text(json.dumps(read, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(read)


def effect():
    """Does the old text help? The first training of train.py, twice without and twice with it. Two trainings on the same rows
    differ only by chance, so only a larger gap than theirs counts."""
    rows = load()[0]
    words = word_list(split(rows, "train"))
    worst = {name: [Row(text, 0, frozenset(), -1) for _, text in patient_search(url, words)[0]] for name, url in (("web pages", WEB_2019), ("computer questions", FORUM_2021))}
    train, val, test = ([r for r in split(rows, part) if "own" not in r.sources] for part in ("train", "val", "test"))
    first, exam = Detector.load(WEIGHTS / "plain"), exams(rows)
    calm, _ = false_alarms(first, found_in_old_text(), all_test_texts(rows) + [r.text for parts in worst.values() for r in parts])

    def trained(rows, seed):
        rng, neural = random.Random(seed), NeuralModel()
        texts, labels = build(rows, neural, rng, extra_tricks=False)
        fit_neural(neural, texts, labels, 4, 5e-4, seed, judge=judge_on(val, neural))
        return finish(WordModel().fit(texts, labels), neural, val, rng, extra_tricks=False)

    out = {"without old text": [], "with old text": []}
    for name, more, seed in (("without old text", [], 0), ("with old text", calm, 0), ("without old text", [], 1), ("with old text", calm, 1)):
        det = trained(train + more, seed) if more or seed else first
        out[name].append({"trained_on": len(train + more), "test": report(det, test),
                          "texts_from_elsewhere_blocked": {k: rate(det.score(texts) >= det.threshold) for k, (texts, _) in exam.items()},
                          "worst_old_parts": {k: report(det, [r for r in test if r.label] + parts) for k, parts in worst.items()}})
        print(name, json.dumps(out[name][-1]), flush=True)
    Path("results/old_text_effect.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    effect() if "--effect" in sys.argv else main()
