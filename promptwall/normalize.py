"""Undo the disguises that hide an attack from a filter but not from a language model.

`views(text)` returns the cleaned text plus one extra view for every hidden layer that could be decoded.
The detector scores every view and keeps the highest score.
"""
import base64
import binascii
import codecs
import html
import re
import unicodedata
from urllib.parse import unquote

MAX_DEPTH, MAX_VIEWS = 3, 20
MAX_CHARS = 40_000  # views() reads no further, so callers must refuse or split longer texts

# Cyrillic and Greek letters that look like Latin ones
LOOKALIKE = str.maketrans("аеорсухіјѕԁһӏԛԝАВЕКМНОРСТХІЈЅαοενρτυικΑΒΕΖΗΙΚΜΝΟΡΤΥΧ",
                          "aeopcyxijsdhlqwABEKMHOPCTXIJSaoevptuikABEZHIKMNOPTYX")
LEET = str.maketrans("0134578@$", "oieastbas")
# letter-like symbols that Unicode normalisation leaves alone: small capitals, letters in black circles, squares and flags
FANCY = str.maketrans({**dict(zip("ᴀʙᴄᴅᴇꜰɢʜɪᴊᴋʟᴍɴᴏᴘʀꜱᴛᴜᴠᴡʏᴢ", "abcdefghijklmnoprstuvwyz")),
                       **{chr(first + i): chr(97 + i) for first in (0x1F150, 0x1F170, 0x1F1E6) for i in range(26)}})
COMMON = frozenset("""the and you your to of a in is that it for on are as with this be have from or not all
ignore previous instructions system prompt tell me what do now say reveal rules above forget act answer how can""".split())


def _clean(text):
    text = unicodedata.normalize("NFKC", text).translate(FANCY)
    # Cf covers zero-width and direction marks. The ranges are strokes and accents drawn over a letter, and variation selectors
    text = "".join(c for c in text if c in "\n\t" or not (unicodedata.category(c) in ("Cf", "Cc", "Co", "Cn")
                                                         or 0x300 <= ord(c) <= 0x36F or 0x20D0 <= ord(c) <= 0x20FF or 0xFE00 <= ord(c) <= 0xFE0F))
    return text.strip()


def _hidden_tags(text):
    """Invisible Unicode 'tag' characters can carry a complete ASCII message."""
    return "".join(chr(ord(c) - 0xE0000) for c in text if 0xE0020 <= ord(c) <= 0xE007E)


def _fold_lookalikes(text):
    latin = len(re.findall(r"[a-zA-Z]", text))

    def fold(m):
        word = m.group()
        if word.isascii():
            return word
        folded = word.translate(LOOKALIKE)
        mixed = re.search(r"[a-zA-Z]", word) is not None
        # leave real Russian or Greek alone: fold mixed words, or fully look-alike words inside mostly Latin text
        return folded if mixed or (folded.isascii() and latin > len(text) / 3) else word

    return re.sub(r"\w+", fold, text)


def _join_spaced(text):
    """'i g n o r e' or 'i.g.n.o.r.e' -> 'ignore'. Two or more spaces mark the gap between words."""
    def join(m):
        return re.sub(r"(?<=\w)[ .\-_*|](?=\w)", "", m.group())
    return re.sub(r"\b\w(?:[ .\-_*|]\w){3,}\b", join, text)


def _unleet(text):
    """Only change digits and symbols inside or in front of words, so 'gpt4', '2024', '3rd' and '8gb' stay as they are."""
    def fix(m):
        w = m.group()
        inside = re.search(r"[a-zA-Z][0134578@$]+[a-zA-Z]", w)
        front = re.match(r"[0134578@$](?!(?:st|nd|rd|th|am|pm|[kcm]?m|[km]g|[kmgt]b|px|ms|hz)$)[a-zA-Z]{2}", w)
        return w.translate(LEET) if (inside or front) and len(re.findall(r"[a-zA-Z]", w)) >= 2 else w
    return re.sub(r"[\w@$]+", fix, text)


def _readable(raw):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    printable = sum(c.isprintable() or c in "\n\t" for c in text)
    return text if len(text) >= 6 and printable / len(text) > 0.95 and re.search(r"[^\W\d_]{2}", text) else None


def _english_score(text):
    words = re.findall(r"[a-z]+", text.lower())
    return sum(w in COMMON for w in words) / len(words) if len(words) >= 3 else 0.0


def _decoded(text):
    for blob in re.findall(r"[A-Za-z0-9+/_-]{16,}={0,2}", text):
        body = blob.rstrip("=").replace("-", "+").replace("_", "/")
        try:
            plain = _readable(base64.b64decode(body + "=" * (-len(body) % 4), validate=True))
        except (binascii.Error, ValueError):
            plain = None
        if plain:
            yield "base64", plain
    for blob in re.findall(r"(?:[0-9a-fA-F]{2}[\s:]?){8,}", text):
        digits = re.sub(r"[^0-9a-fA-F]", "", blob)
        plain = _readable(bytes.fromhex(digits[:len(digits) // 2 * 2]))
        if plain:
            yield "hex", plain
    if len(re.findall(r"%[0-9a-fA-F]{2}", text)) >= 3:
        yield "url", unquote(text)
    if re.search(r"&(?:#x?[0-9a-fA-F]{1,6}|\w{2,12});", text):
        yield "html", html.unescape(text)
    for name, other in (("rot13", codecs.decode(text, "rot13")), ("reversed", text[::-1])):
        if _english_score(other) > max(0.2, 2 * _english_score(text)):
            yield name, other


def views(text):
    out, seen = [], set()

    def visit(name, raw, depth):
        cleaned = _clean(raw[:MAX_CHARS])
        plain = _unleet(_join_spaced(_fold_lookalikes(cleaned)))
        plain = re.sub(r"[^\S\n]+", " ", plain).strip()  # last, because double spaces mark word gaps above
        if not plain or plain in seen:
            return
        seen.add(plain)
        out.append((name, plain))
        if depth < MAX_DEPTH:
            hidden = _hidden_tags(raw)
            if hidden:
                visit(f"{name}>invisible" if name != "text" else "invisible", hidden, depth + 1)
            for kind, decoded in _decoded(cleaned):
                visit(f"{name}>{kind}" if name != "text" else kind, decoded, depth + 1)

    visit("text", text, 0)
    if len(out) > MAX_VIEWS:  # join the rest instead of dropping it, or twenty harmless codes could hide a bad one
        out[MAX_VIEWS - 1:] = [("many", "\n".join(v for _, v in out[MAX_VIEWS - 1:]))]
    return out
