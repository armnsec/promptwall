"""The three detectors and the ensemble. Weights are plain numpy files: loading them can never run code,
which a pickle could, and that matters for a security tool.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_union
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .normalize import views
from .rules import matched

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
WEIGHTS = Path(__file__).resolve().parent.parent / "weights"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # a graphics card is only needed for the training


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class WordModel:
    """TF-IDF on words and character pieces + logistic regression. Fast, and catches spelling tricks."""

    def __init__(self):
        kw = {"n_features": 2 ** 17, "alternate_sign": False, "norm": None, "dtype": np.float32}
        self.hash = make_union(HashingVectorizer(ngram_range=(1, 2), **kw),
                               HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), **kw))

    def _features(self, texts):
        return self._weigh(self.hash.transform(texts).tocsr())

    def _weigh(self, x):
        x.data = 1 + np.log(x.data)
        x = x.multiply(self.idf).tocsr()
        norms = np.sqrt(np.asarray(x.multiply(x).sum(1)).ravel())
        x.data /= np.repeat(np.maximum(norms, 1e-9), np.diff(x.indptr))
        return x

    def fit(self, texts, labels):
        counts = self.hash.transform(texts).tocsr()  # nine tenths of the time, so only once
        df = np.bincount(counts.indices, minlength=counts.shape[1])
        self.idf = (np.log((1 + len(texts)) / (1 + df)) + 1).astype(np.float32)
        lr = LogisticRegression(C=20, max_iter=2000, class_weight="balanced").fit(self._weigh(counts), labels)
        self.coef, self.bias = lr.coef_[0].astype(np.float32), float(lr.intercept_[0])
        return self

    def logits(self, texts):
        return self._features(texts) @ self.coef + self.bias


class LoRA(nn.Module):
    """output = W x + scale * B A x. W is frozen; only the thin matrices A and B are trained."""

    def __init__(self, base, rank=16, alpha=32):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=DEVICE))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=DEVICE))
        nn.init.kaiming_uniform_(self.a, a=5 ** 0.5)

    def forward(self, x):
        return self.base(x) + (x @ self.a.T) @ self.b.T * self.scale


class NeuralModel:
    """MiniLM fine-tuned with LoRA and a small classification head."""

    def __init__(self, max_tokens=128):
        self.tok = AutoTokenizer.from_pretrained(ENCODER)
        self.net = AutoModel.from_pretrained(ENCODER).eval().to(DEVICE)
        self.head = nn.Linear(self.net.config.hidden_size, 1).to(DEVICE)
        self.max_tokens = max_tokens

    def add_lora(self):
        for p in self.net.parameters():
            p.requires_grad = False
        for name, m in [(n, m) for n, m in self.net.named_modules() if isinstance(m, nn.Linear) and ".layer." in n]:
            parent, _, leaf = name.rpartition(".")
            setattr(self.net.get_submodule(parent), leaf, LoRA(m))
        return [p for p in self.net.parameters() if p.requires_grad]

    def forward(self, texts):
        batch = self.tok(texts, padding=True, truncation=True, max_length=self.max_tokens + 8, return_tensors="pt").to(DEVICE)
        hidden = self.net(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        return self.head(F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1) * 16)[:, 0]

    @torch.inference_mode()
    def logits(self, texts, batch_size=64):
        order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), np.zeros(len(texts))
        for i in range(0, len(order), batch_size):  # similar lengths together = less padding
            part = order[i:i + batch_size]
            out[part] = self.forward([texts[j] for j in part]).cpu().numpy()
        return out

    def pieces(self, text, stride=96):
        """Cut a long text into overlapping parts the model can read completely, so nothing hides behind its limit."""
        spans = self.tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)["offset_mapping"]
        size = self.max_tokens - 2
        if len(spans) <= size:
            return [text]
        return [text[spans[i][0]:spans[min(i + size, len(spans)) - 1][1]] for i in range(0, len(spans) - size + stride, stride)]

    def save(self, path):
        out = {"head.w": self.head.weight.detach().cpu().numpy(), "head.b": self.head.bias.detach().cpu().numpy()}
        for name, m in self.net.named_modules():
            if isinstance(m, LoRA):
                out[f"{name}.a"] = m.a.detach().cpu().numpy().astype(np.float16)
                out[f"{name}.b"] = (m.b.detach().cpu().numpy() * m.scale).astype(np.float16)
        np.savez_compressed(path, **out)

    def load(self, path):
        with np.load(path) as d, torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(d["head.w"]))
            self.head.bias.copy_(torch.from_numpy(d["head.b"]))
            for name in {k[:-2] for k in d if not k.startswith("head.")}:
                a, b = (torch.from_numpy(d[f"{name}.{x}"].astype(np.float32)).to(DEVICE) for x in "ab")
                self.net.get_submodule(name).weight += b @ a
        return self


class Detector:
    """Word model + neural model + rules, combined by a small logistic regression fitted on validation data."""

    def __init__(self, words, neural, mix=None, threshold=0.5, normalise=True):
        self.words, self.neural, self.mix, self.threshold, self.normalise = words, neural, mix, threshold, normalise

    def _signals(self, texts):
        return np.column_stack([self.words.logits(texts), self.neural.logits(texts), [len(matched(t)) for t in texts]])

    def parts(self, text):
        """[(how it was hidden, text)] for every part of every view, which is what the models read."""
        seen_as = (views(text) if self.normalise else [("text", text)]) or [("text", " ")]
        return [(name, p) for name, v in seen_as for p in self.neural.pieces(v)]

    def explain(self, texts):
        """Returns [(probability, how it was hidden, the most suspicious part)]."""
        parts = [self.parts(t) for t in texts]
        flat = [p for ps in parts for _, p in ps]
        scores = iter(self._signals(flat) @ self.mix[:3] + self.mix[3] if flat else [])
        worst = [max((float(next(scores)), name, p) for name, p in ps) for ps in parts]
        return [(float(sigmoid(s - self.mix[4] * np.log(len(ps)))), name, p) for (s, name, p), ps in zip(worst, parts)]

    def score(self, texts):
        return np.array([p for p, _, _ in self.explain(texts)])

    def fit_mix(self, texts, labels, harmless):
        """Fitted on texts neither model was trained on, so the output is a usable probability."""
        lr = LogisticRegression(C=1.0).fit(self._signals(texts), labels)
        self.mix = np.append(lr.coef_[0], lr.intercept_[0])
        scores = self._signals([p for t in harmless for _, p in self.parts(t)]) @ self.mix[:3] + self.mix[3]
        self.mix = np.append(self.mix, growth(scores))
        return self

    def save(self, folder=WEIGHTS):
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "words.npz", idf=self.words.idf.astype(np.float16),
                            coef=self.words.coef.astype(np.float16), bias=self.words.bias, mix=self.mix,
                            threshold=self.threshold)
        self.neural.save(folder / "neural.npz")

    @classmethod
    def load(cls, folder=WEIGHTS):
        words = WordModel()
        with np.load(folder / "words.npz") as d:
            words.idf, words.coef = d["idf"].astype(np.float32), d["coef"].astype(np.float32)
            words.bias, mix, threshold = float(d["bias"]), d["mix"], float(d["threshold"])
        return cls(words, NeuralModel().load(folder / "neural.npz"), mix, threshold)


def growth(scores):
    """A long text has many parts, and every part is one more chance for a false alarm. Above their 95 % mark the scores of
    harmless parts fall off exponentially, and the highest of n such values grows by this number times log(n)."""
    mark = np.quantile(scores, 0.95)
    return float((scores[scores > mark] - mark).mean())


def threshold_for(scores, labels, max_false_alarms=0.005):
    """Lowest threshold that blocks at most this share of harmless texts."""
    harmless = np.sort(np.asarray(scores)[np.asarray(labels) == 0])[::-1]
    allowed = int(max_false_alarms * len(harmless))
    return float(np.nextafter(harmless[allowed], 1)) if allowed < len(harmless) else 0.0
