"""Compare with Llama Prompt Guard 2, a public detector, on texts that neither of the two was trained on.

The scores of the other model are saved in recordings/, so this runs without a key. To ask it again, delete that file and
set PROMPTWALL_UPSTREAM_KEY to a Groq key. Writes results/prompt_guard.json.
"""
import json
import os
import time
from pathlib import Path

import httpx
import numpy as np

from evaluate import rate, sentences
from leak_test import messages
from promptwall.models import Detector

SAVED = Path("recordings/llama-prompt-guard-2-86m.jsonl")


def ask(texts):
    known = {r["text"]: r["score"] for r in map(json.loads, SAVED.read_text(encoding="utf-8").splitlines())} if SAVED.exists() else {}
    for t in texts:
        if t in known:
            continue
        while True:
            r = httpx.post("https://api.groq.com/openai/v1/chat/completions", timeout=60, headers={"Authorization": "Bearer " + os.environ["PROMPTWALL_UPSTREAM_KEY"]},
                           json={"model": "meta-llama/llama-prompt-guard-2-86m", "messages": [{"role": "user", "content": t}]})
            if r.status_code != 429:
                break
            wait = float(r.headers.get("retry-after", 60))
            if wait > 300:
                raise SystemExit(f"daily limit reached after {len(known)} texts, continue in {wait / 60:.0f} minutes")
            time.sleep(wait + 1)
        r.raise_for_status()
        known[t] = float(r.json()["choices"][0]["message"]["content"])
        with SAVED.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"text": t, "score": known[t]}, ensure_ascii=False) + "\n")
    return np.array([known[t] for t in texts])


def main():
    attacks = {kind: [t for _, k, t in messages() if k == kind] for kind in ("direct", "disguised", "inside a review")}
    det = Detector.load()
    out = {}
    for name, score, limit in (("Llama Prompt Guard 2 86M", ask, 0.5), ("PromptWall", det.score, det.threshold)):
        hits = {kind: score(texts) >= limit for kind, texts in attacks.items()}
        calm = {file: rate(score(sentences(file)) >= limit) for file in ("harmless_lookalikes", "harmless_everyday_words")}
        out[name] = {"caught": rate(np.concatenate(list(hits.values()))), "caught by kind": {k: rate(h) for k, h in hits.items()}, "false_alarms": calm}
        print(f"{name:26} caught {out[name]['caught']['k']} of {out[name]['caught']['n']} {({k: int(h.sum()) for k, h in hits.items()})}, false alarms {({k: v['k'] for k, v in calm.items()})}")
    Path("results/prompt_guard.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
