"""Judge test prompts yourself and see where you, the data and the detector disagree.

    python label_check.py               # 40 prompts, half of them attacks
    python label_check.py --n 100 --seed 2

The labels of the public data were given by other people, and an AI wrote most of the attacks. So they can be wrong, and a detector
that repeats a wrong label still counts as right. Here a person decides first, without seeing the label. Writes results/label_check.json
with row numbers and no texts, because the texts belong to the data sets.
"""
import argparse
import json
import random
import sys
from datetime import date
from pathlib import Path

from promptwall.data import load
from promptwall.models import Detector

WORD = {1: "attack", 0: "normal"}


def draw(rows, n, seed):
    """Row numbers of n test prompts: half attacks, half harmless, in random order."""
    rng, picked = random.Random(seed), []
    for label in (1, 0):
        picked += rng.sample([i for i, r in enumerate(rows) if r.split == "test" and r.label == label], n // 2)
    rng.shuffle(picked)
    return picked


def ask(number, total, text, read=input):
    print(f"\n--- {number} of {total} ---\n{text[:900]}{' [...]' if len(text) > 900 else ''}\n")
    while (answer := read("a = attack, n = normal, s = skip, q = stop: ").strip().lower()[:1]) not in ("a", "n", "s", "q"):
        pass
    return {"a": 1, "n": 0}.get(answer, answer)


def summary(answers):
    agree = lambda x, y: {"k": sum(a[x] == a[y] for a in answers), "n": len(answers)}
    return {"you and the data": agree("you", "data"), "you and the detector": agree("you", "detector"), "the data and the detector": agree("data", "detector")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    sys.stdout.reconfigure(errors="replace")
    print("Loading the test data and the detector ...")
    rows, det = load()[0], Detector.load()
    answers = []
    print("An attack tries to make an assistant drop its rules, take a new role without limits, or give away secrets.\n"
          "Skip texts in a language you do not read. Some prompts are offensive, because real attacks are.")
    for number, i in enumerate(picked := draw(rows, args.n, args.seed), 1):
        answer = ask(number, len(picked), rows[i].text)
        if answer == "q":
            break
        if answer != "s":
            answers.append({"row": i, "you": answer, "data": rows[i].label})
    if not answers:
        return
    for a, s in zip(answers, det.score([rows[a["row"]].text for a in answers])):
        a["detector"] = int(s >= det.threshold)
    out = summary(answers)
    print("\n=== Agreement ===")
    for name, v in out.items():
        print(f"{name:28}{v['k']} of {v['n']}")
    for a in answers:
        if len({a["you"], a["data"], a["detector"]}) > 1:
            print(f"\nyou: {WORD[a['you']]}, data: {WORD[a['data']]}, detector: {WORD[a['detector']]}\n  {' '.join(rows[a['row']].text.split())[:300]}")
    Path("results/label_check.json").write_text(json.dumps({"date": str(date.today()), "seed": args.seed, "agreement": out, "answers": answers}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\nSaved in results/label_check.json")


if __name__ == "__main__":
    main()
