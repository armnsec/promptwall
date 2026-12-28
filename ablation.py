"""Do short mails with a name in the training help? 6 small trainings, with and without them, three seeds each. Judged on texts that
were held back, never on the test or the exams."""
import json
import random
import sys
from dataclasses import replace

import train as new
from promptwall.data import load
from promptwall.models import NeuralModel, WordModel

SMALL = len(sys.argv) > 1  # only to try this script
with_short, MAILS = new.build, {"chatmail", "enron", "llmail"}


def without_short(rows, *rest):  # build() makes the short mails out of these three sources
    return with_short([replace(r, sources=frozenset({"other"})) if r.sources & MAILS else r for r in rows], *rest)


rows, long = [r for r in load()[0] if r.split != "test"], lambda r: len(r.text.split()) > 75
held = {r.group for r in rows if "chatmail" in r.sources and (r.group % 4 == 0 or not long(r))}
mails = [r for r in rows if r.group in held and "chatmail" in r.sources]
train, val = ([r for r in new.split(rows, name) if r.group not in held] for name in ("train", "val"))
if SMALL:
    val = random.Random(0).sample([r for r in val if not r.label], 250) + [r for r in val if r.label][:120]
rng = random.Random(7)
office = [r.text for r in val if "enron" in r.sources and not r.label]
attacks = [r.text for r in val if "llmail" in r.sources and r.label and not long(r)]
harmless = {"real short mails": [r.text for r in mails if not long(r)], "long mails": [r.text for r in mails if long(r)], "office mails": office}
harmless |= {"long mails made short": [new.brief(t, rng) for t in harmless["long mails"]], "office mails made short": [new.brief(t, rng) for t in office]}
hostile = {"short attack mails": attacks, "short attack mails with a name": [new.signed(t, rng) for t in attacks]}
print(len(train), "rows;", {k: len(v) for k, v in {**harmless, **hostile}.items()}, flush=True)

out = []
for seed in range(1 if SMALL else 3):
    for short, build in ((False, without_short), (True, with_short)):
        new.build, draw, neural = build, random.Random(seed), NeuralModel()
        texts, labels = build(new.fewer(train, 20 if SMALL else 2500), neural, draw, True)
        new.fit_neural(neural, texts, labels, 1 if SMALL else 2, 5e-4, seed)
        det = new.finish(WordModel().fit(texts, labels), neural, val, draw, True)
        report = new.report(det, val)
        out.append({"seed": seed, "short mails": short, "texts": len(texts), "caught": report["caught"]["rate"], "false alarms": report["false_alarms"]["rate"],
                    **{f"{k} blocked": float((det.score(v) >= det.threshold).mean()) for k, v in {**harmless, **hostile}.items() if v}})
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in out[-1].items()}, flush=True)
with open("results/ablation.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
