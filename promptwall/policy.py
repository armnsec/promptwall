"""Settings of the gateway, read from a small TOML file. Unknown names are an error, so a typo cannot weaken security."""
import tomllib
from dataclasses import dataclass, fields


def letters(text):
    """Only letters and digits, so 'AB-12' is also found as 'a b 1 2'."""
    return "".join(c for c in text.lower() if c.isalnum())


@dataclass(frozen=True)
class Policy:
    mode: str = "block"                  # "block", or "monitor" to only record what would have been blocked
    threshold: float | None = None       # None = the value picked on validation data during training
    on_error: str = "block"              # what to do when the detector itself fails: "block" or "allow"
    allow_images: bool = False           # images cannot be scanned, so they are refused unless you accept that risk
    max_prompt_overlap: float = 0.2      # withhold a reply that repeats more than this share of the system prompt
    image_hosts: frozenset = frozenset() # hosts whose images may appear in replies
    protected: frozenset = frozenset()   # words that must never appear in a reply, such as codes in your system prompt

    def __post_init__(self):
        if self.mode not in ("block", "monitor") or self.on_error not in ("block", "allow"):
            raise ValueError("mode must be block/monitor and on_error must be block/allow")
        if any(not letters(p) for p in self.protected):
            raise ValueError("a protected word needs letters or digits, an empty one would match every reply")

    @classmethod
    def read(cls, path):
        with open(path, "rb") as f:
            data = tomllib.load(f)
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        return cls(**{**data, **{k: frozenset(data.get(k, ())) for k in ("image_hosts", "protected")}})
