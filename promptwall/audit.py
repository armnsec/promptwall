"""Tamper-evident decision log. Every line is signed together with the signature of the line before it, so changing,
removing or reordering any earlier line breaks the chain. Prompts themselves are never stored, only their hash.

    python -m promptwall.audit audit.jsonl      # verify a log, reads the key from PROMPTWALL_AUDIT_KEY
"""
import hashlib
import hmac
import json
import os
import sys
import threading
import time
from pathlib import Path


def _sign(key, previous, body):
    return hmac.new(key, (previous + json.dumps(body, sort_keys=True)).encode(), hashlib.sha256).hexdigest()


class AuditLog:
    def __init__(self, path, key):
        if not key:
            raise ValueError("the audit log needs a key")
        self.path, self.key, self.lock = Path(path), key.encode(), threading.Lock()
        self.last, self.count = verify(self.path, key) if self.path.exists() else ("", 0)

    def write(self, event, text="", **details):
        with self.lock:
            body = {"n": self.count, "time": round(time.time(), 3), "event": event,
                    "text_sha256": hashlib.sha256(text.encode("utf-8", "replace")).hexdigest(), **details}
            signature = _sign(self.key, self.last, body)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({**body, "signature": signature}) + "\n")
            self.last, self.count = signature, self.count + 1


def verify(path, key):
    """Return (last signature, number of lines) or raise ValueError at the first bad line.

    Cutting lines off the end cannot be seen from the file alone: compare the count with a copy kept elsewhere.
    """
    last, n = "", 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            body = json.loads(line)
            signature = body.pop("signature")
        except (ValueError, KeyError, AttributeError):
            raise ValueError(f"line {n + 1} is not a valid log entry") from None
        if not hmac.compare_digest(signature, _sign(key.encode(), last, body)):
            raise ValueError(f"line {n + 1} was changed, or a line before it is missing")
        last, n = signature, n + 1
    return last, n


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        print(f"OK: {verify(sys.argv[1], os.environ['PROMPTWALL_AUDIT_KEY'])[1]} entries, chain intact")
    except ValueError as e:
        sys.exit(f"TAMPERED: {e}")
