"""Checks on what the model says: leaked secrets, a leaked system prompt, and links that smuggle data out."""
import re
from urllib.parse import urlsplit

HOLD = 80  # characters kept back while streaming; longer than any secret that may contain spaces


def _digits(s):
    return [int(c) for c in s if c.isdigit()]


def luhn(s):
    """Checksum of payment cards."""
    d = _digits(s)[::-1]
    return 13 <= len(d) <= 19 and (sum(d[::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])) % 10 == 0


_MUL = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
        [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
        [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
        [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_PERM = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
         [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
         [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff(s):
    """Checksum of Aadhaar numbers."""
    c = 0
    for i, d in enumerate(reversed(_digits(s))):
        c = _MUL[c][_PERM[i % 8][d]]
    return c == 0


SECRETS = [(name, re.compile(p, re.S), check) for name, p, check in [
    ("private key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", None),
    ("AWS key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", None),
    ("GitHub token", r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_\w{40,})", None),
    ("Slack token", r"\bxox[abprs]-[A-Za-z0-9-]{10,}", None),
    ("API key", r"\b(?:sk|gsk|pk|rk)[-_][A-Za-z0-9_-]{20,}", None),
    ("JWT", r"\beyJ[\w-]{8,}\.eyJ[\w-]{8,}\.[\w-]{8,}", None),
    ("payment card", r"\b\d(?:[ -]?\d){12,18}\b", luhn),
    ("Aadhaar number", r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b", verhoeff),
    ("PAN number", r"\b[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z]\b", None),
]]


def _external(url, allowed):
    """True if a browser would fetch this address from a host that is not allowed. Tolerates the same sloppy
    spellings a browser does, such as 'https:/evil.test' or a line break inside the address."""
    url = re.sub(r"[\t\r\n]", "", url).strip()
    url = re.sub(r"^(?:https?:[\\/]*|[\\/]{2,})", "https://", url, flags=re.I)
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return True
    return bool(host) and host not in allowed


def _image_at(text, at):
    """Read the image that starts at `at` with '![' or '<img'. Plain string searches stay fast on hostile text.

    Returns (end, url), or None when the text stops before the image is complete.
    url is None for '![name]' and '![name][ref]', whose address stands elsewhere in the text.
    """
    if text[at] == "<":
        end = text.find(">", at)
        if end < 0:
            return None
        src = re.search(r"""src\s*=\s*(?:"([^"]*)|'([^']*)|([^\s>]*))""", text[at:end], re.I)
        return end + 1, (src[1] or src[2] or src[3] or "") if src else ""
    label = text.find("]", at, at + 1000)
    if label < 0:
        return None if len(text) < at + 1000 else (at + 2, None)
    if label + 1 == len(text):
        return None
    if text[label + 1] != "(":
        return label + 1, None
    end = text.find(")", label)
    return None if end < 0 else (end + 1, (text[label + 2:end].strip(" <>\t\n").split() or [""])[0])


def _findings(text, image_hosts):
    """[(start, end, replacement, what)] without overlaps, in order."""
    found = [(m.start(), m.end(), f"[{name} removed]", name) for name, pattern, check in SECRETS
             for m in pattern.finditer(text) if check is None or check(m.group())]
    for m in re.finditer(r"!\[|<img\b", text, re.I):  # chat windows load images by themselves, so a URL can carry data away
        end, url = _image_at(text, m.start()) or (m.end(), None)
        if url is None:
            found.append((m.start(), m.start() + 1, "", ""))  # without the '!' it is a link, and links do not load alone
        elif _external(url, image_hosts):
            found.append((m.start(), end, "[external image removed]", "external image"))
    out = []
    for f in sorted(found, key=lambda f: (f[0], -f[1])):
        if not out or f[0] >= out[-1][1]:
            out.append(f)
    return out


def redact(text, image_hosts=frozenset()):
    """Return (safe text, list of what was removed)."""
    parts, at, names = [], 0, []
    for start, end, replacement, name in _findings(text, image_hosts):
        parts += [text[at:start], replacement]
        names += [name] if name else []
        at = end
    return "".join(parts) + text[at:], names


def _runs(text, n=6):
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def prompt_overlap(system, texts):
    """Share of the system prompt's six-word runs that show up in one of the texts: a reply and its decoded views."""
    secret = _runs(system)
    return max((len(secret & _runs(t)) / len(secret) for t in texts), default=0.0) if secret else 0.0


class StreamGuard:
    """Redacts a reply that arrives in small pieces, even when a secret is split across several of them."""

    def __init__(self, image_hosts=frozenset()):
        self.image_hosts, self.pending, self.removed = image_hosts, "", []

    def _safe_length(self):
        """How much can be released now without cutting through something that may still turn out to be a secret."""
        s, cut = self.pending, len(self.pending) - HOLD
        key = s.rfind("-----BEGIN")
        if key >= 0 and "-----END" not in s[key:]:
            cut = min(cut, key)
        image = next((m.start() for m in re.finditer(r"!\[|<img\b", s, re.I) if _image_at(s, m.start()) is None), cut)
        cut = min(cut, image)
        while cut > 0 and not s[cut - 1].isspace():
            cut -= 1
        for start, end, _, _ in _findings(s, self.image_hosts):
            if start < cut < end:
                cut = start
        return max(cut, 0)

    def _release(self, n):
        ready, self.pending = self.pending[:n], self.pending[n:]
        text, names = redact(ready, self.image_hosts)
        self.removed += names
        return text

    def feed(self, piece):
        self.pending += piece
        return self._release(self._safe_length())

    def finish(self):
        return self._release(len(self.pending))
