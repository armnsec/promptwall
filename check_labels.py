"""Which of the unread labels are probably wrong? Run it before train.py when training_texts/label_votes.txt has changed.

Independent readers labelled about 4,000 texts without seeing the public label, and rejected almost every fourth public attack.
Nobody can read all the others. So a small detector learns from the checked texts what the readers call an attack, and then judges
the unread texts of the same sources. Its own quality is measured on checked texts that it has not learned from.
It sees and changes the training part only. About 10 minutes on a graphics card.

    python check_labels.py          # writes training_texts/doubtful_labels.txt and results/label_quality.json
    python check_labels.py --effect # is a model that learns from the cleaned labels really better? Writes results/cleaning_effect.json
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from evaluate import rate
from promptwall.data import DOUBTFUL, SOURCES, UNSURE, VOTES, fingerprint, key, load, notes
from promptwall.models import NeuralModel, WordModel
from train import build, finish, fit_neural, readable, report, split

FOLDS = 5
# sources that people labelled in a hurry. The prompts of the password game have a better rule already: 78 of 86 that were read are attacks
HURRY = UNSURE - {"mosscap"} | {"oasst"}


def judges(texts, labels):
    """Train both models, return a function that gives the two scores of a text."""
    neural = NeuralModel()
    first = lambda ts: [neural.pieces(t)[0] for t in ts]
    fit_neural(neural, first(texts), np.array(labels, np.float32), 3, 5e-4, 0)
    words = WordModel().fit(texts, labels)
    return lambda ts: np.column_stack([words.logits(ts), neural.logits(first(ts))])


def main():
    votes, rows = notes(VOTES), [r for r in load(without_doubtful=False)[0] if r.split == "train" and "own" not in r.sources]
    texts, labels = [readable(r.text)[:4000] for r in rows], np.array([r.label for r in rows])
    given = np.array([votes.get(fingerprint(key(r.text)), "") for r in rows])
    checked, unread = np.where(given != "")[0], np.where((given == "") & np.array([bool(r.sources & HURRY) for r in rows]))[0]
    # texts from sources without wrong labels show the models what ordinary questions and mails look like
    rest = random.Random(0).sample(np.where((given == "") & ~np.array([bool(r.sources & HURRY) for r in rows]))[0].tolist(), 20_000)

    fold = np.random.default_rng(0).permutation(max(r.group for r in rows) + 1)[[r.group for r in rows]] % FOLDS
    seen, scores = np.concatenate([checked, rest]), np.zeros((len(rows), 2))
    for k in range(FOLDS):
        learn, ask = seen[fold[seen] != k], checked[fold[checked] == k]
        scores[ask] = judges([texts[i] for i in learn], labels[learn])([texts[i] for i in ask])
    mix = LogisticRegression(class_weight="balanced").fit(scores[checked], labels[checked])
    scores[unread] = judges([texts[i] for i in seen], labels[seen])([texts[i] for i in unread])
    attack = mix.decision_function(scores) > 0

    # `labels` of a checked text is what the reader said. A disputed text is one where the public label was the other one
    public = np.where([r.sure for r in rows], labels, 1 - labels)
    quality = {"model_agrees_with_readers": {"auroc": float(roc_auc_score(labels[checked], mix.decision_function(scores[checked]))), **rate(attack[checked] == labels[checked])}, "public_labels": {}}
    for name, label in (("attack", 1), ("harmless", 0)):
        for source in [None, *SOURCES]:
            here = [i for i in checked if public[i] == label and (source is None or source in rows[i].sources)]
            if len(here) >= 50:
                stays = [i for i in here if attack[i] == label]
                quality["public_labels"][f"{source or 'all'}, labelled {name}"] = {
                    "wrong": rate(labels[here] != label), "still_wrong_after_this_check": rate(labels[stays] != label),
                    "right_labels_lost": rate(attack[[i for i in here if labels[i] == label]] != label)}
    doubtful = [i for i in unread if attack[i] != labels[i]]
    quality["unread"] = {"texts": len(unread), "left_out": len(doubtful), "left_out_attacks": int(labels[doubtful].sum())}
    DOUBTFUL.write_text("# Fingerprints of unread texts whose public label is probably wrong, found by check_labels.py\n"
                        + "\n".join(sorted(fingerprint(key(rows[i].text)) for i in doubtful)) + "\n", encoding="utf-8", newline="\n")
    Path("results/label_quality.json").write_text(json.dumps(quality, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(quality, indent=1))


def effect():
    """The same training with the public labels as they come and with the cleaned ones, tested on the same texts."""
    # every text of the sources with many wrong labels, and always the same quarter of the others
    chosen = lambda r: r.sources & (UNSURE - {"mosscap"}) or int(fingerprint(key(r.text)), 16) % 4 == 0
    out = {}
    for name, rows in (("public labels", load(public_labels=True)[0]), ("cleaned labels", load()[0])):
        train, val, test = ([r for r in split(rows, part) if "own" not in r.sources] for part in ("train", "val", "test"))
        rng, neural = random.Random(0), NeuralModel()
        texts, labels = build([r for r in train if chosen(r)], neural, rng, extra_tricks=False)
        det = finish(WordModel().fit(texts, labels), fit_neural(neural, texts, labels, 2, 5e-4, 0), val, rng, extra_tricks=False)
        out[name] = {"trained_on": len(texts), "test": report(det, test)}
        print(name, json.dumps(out[name]), flush=True)
    Path("results/cleaning_effect.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    effect() if "--effect" in sys.argv else main()
