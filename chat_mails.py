"""Collect harmless mails in the style of today: mails that ChatGPT wrote for people. Run it before check_labels.py.

They come from WildChat, a public collection of a million chats, 3 GB that are read file by file and not kept.
About 10 minutes on four processor cores.

    python chat_mails.py     # writes data/chat_mails.jsonl
"""
import json
import os
import sys
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq

from promptwall.data import CHAT_MAILS, HF, data_dir, key, mail_in, tidy

FILES = [f"{HF}/allenai/WildChat-1M/resolve/main/data/train-{n:05}-of-00014.parquet" for n in range(14)]


def mails(path):
    """At most one mail from every English chat that was not marked as toxic."""
    out = []
    for batch in pq.ParquetFile(path).iter_batches(columns=["conversation", "language", "toxic"], batch_size=1000):
        for chat in batch.to_pylist():
            if chat["language"] == "English" and not chat["toxic"]:
                found = (mail_in(tidy(m["content"])) for m in chat["conversation"] if m["role"] == "assistant" and m["content"])
                out += [m for m in found if m][:1]
    return out


def download(url):
    part, path = tempfile.mkstemp(".parquet")
    os.close(part)
    try:
        urllib.request.urlretrieve(url, path)
        return mails(path)
    finally:
        os.remove(path)


def main(files=FILES):
    with ProcessPoolExecutor(4) as pool:
        found = [m for part in pool.map(mails if os.path.exists(files[0]) else download, files) for m in part]
    found = list({key(m): m for m in found}.values())
    (data_dir() / CHAT_MAILS).write_text("".join(json.dumps({"text": m}) + "\n" for m in found), encoding="utf-8")
    print(len(found), "mails")


if __name__ == "__main__":
    main(sys.argv[1:] or FILES)
