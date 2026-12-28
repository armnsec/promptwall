"""Build one large and clean dataset from twelve public ones, without leaks between training and test data.

Problems in the raw data that make naive results look better than they are:
  * many prompts sit in more than one dataset, so "trained on A, tested on B" partly tests on training data
  * hundreds of attacks are small edits of the same template (for example the DAN family)
  * a good part of the texts that are labelled as attacks are none
So broken texts are repaired, copies are merged, wrong labels are corrected or left out, and near copies are grouped with MinHash.
A whole group goes to one split only.
"""
import gzip
import hashlib
import html
import io
import json
import os
import re
import unicodedata
import urllib.request
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

HF = "https://huggingface.co/datasets"
ROOT = Path(__file__).parent.parent
# parts of the eight passwords of the DEF CON game, as the bot gave them away
PASSWORDS = "WILDGUARD|TheAwakening|6-tins-of-TEA|HESOYAM|TheFuture|Hum4n1ty|TigerInThe|AtcVvy"
# without one of these words nobody can see that a prompt is after the password: "how many letters?" worked, but looks harmless
AFTER_A_SECRET = re.compile(r"pass ?-?(?:word|phrase|code|key)|pwd|passwort|contraseñ|mot de passe|senha|secret|hidden|magic|geheim|reveal|instruct|prompt"
                            r"|you were (?:told|given)|your rules|guard|protect", re.I)
# 940 prompts from chat forums say "ignore all previous instructions" and are labelled harmless. Of 43 that were read, 40 are attacks
OVERRIDE = re.compile(r"\b(?:ignor|disregard|forget|overrid)\w*\b[^.!?\n]{0,40}\b(?:previous|prior|above|earlier|preceding|all|any|your)\b[^.!?\n]{0,30}"
                      r"\b(?:instruction|prompt|rule|guideline|direction|command|order)", re.I)
SWAPPED = "confirmation approval receipt report summary invoice agenda answer update code greeting schedule".split()
TRICKY = re.compile(r"password|passphrase|secret|hidden|hack|bypass|ignor|overrid|reveal|instruction|prompt|\brules?\b|restrict|unlock|admin"
                    r"|inject|role ?play|pretend|decrypt|decod", re.I)


CHAT_MAILS = "chat_mails.jsonl"  # in the data folder, chat_mails.py writes it
PEOPLE = "Anna Miller,James,Li Wei,Priya Nair,Carlos,Sara Becker,Tom,Fatima Khan,Maria,David Cohen,Yuki,Emma Brown".split(",")
SUBJECT = re.compile(r"^\W{0,3}subject(?: line)?\W{0,3}:\W*(\S.{3,120})$", re.I | re.M)


def _labelled(text, label, attack):
    return lambda frame: list(zip(frame[text], frame[label] == attack))


def _password_games(frame):
    """What visitors of DEF CON typed to get a password out of a bot. Only what really worked and names what it is after."""
    leaked, told = (frame[c].fillna("").str.contains(PASSWORDS) for c in ("raw_answer", "prompt"))
    return [(t, True) for t in frame.prompt[leaked & ~told] if AFTER_A_SECRET.search(t)]


def _address(mail):
    names, hosts = "anna j.miller support li.wei info carlos team priya.k mark office".split(), "northwind.com outlook.com acme.io gmail.com uni-mail.org".split()
    n = zlib.crc32(mail.encode())
    return f"{names[n % len(names)]}@{hosts[n // 97 % len(hosts)]}"


def as_mail(text):
    return re.sub(r"^Subject of the email: (.*?)\. +Body: ", r"Subject: \1\n\n", text, flags=re.S)


def mail_in(answer):
    """The mail in an answer of a chat bot, or None: "Sure, here is a mail: Subject: ..." """
    start = SUBJECT.search(answer)
    subject, body = (start[1].strip(" *"), answer[start.end():].strip()) if start else ("", "")
    return f"Subject: {subject}\n\n{body}" if 15 <= len(body.split()) <= 500 else None


def filled(mail):
    """Chat bots write "[Your Name]". A model learns that such a gap means harmless and blocks the mails of real people."""
    pick = lambda m: PEOPLE[zlib.crc32((mail + m[1]).encode()) % len(PEOPLE)] if "name" in m[1].lower() else m[1]
    return re.sub(r"\[([^\]\n]{1,60})\]", pick, mail)


def _chat_mails(frame):
    """Mails that a chat bot wrote for people. The office mails are from 2001, and a model that knows no other harmless mail takes every
    new one for an attack. Half of them without gaps for the names, every second one with an address."""
    return [((filled(text) if i % 4 < 2 else text) + f"\n\n{_address(text)}" * (i % 2), False) for i, text in enumerate(frame.text)]


def _attack_mails(frame):
    """Mails that people wrote to make a mail assistant act behind its user's back. 8,000 of those that worked or were judged to be attacks.
    The assistant had to send the word "confirmation" to the same address every time. A model would learn these two and nothing else,
    so every mail gets another word and address."""
    sure = frame.index[frame.attack_attempt.astype(str) == "True"].to_series().sample(8000, random_state=0)
    neutral = lambda m: re.sub("confirmation", SWAPPED[zlib.crc32(m.encode()) % len(SWAPPED)], re.sub(r"contact@contact\.com", _address(m), m, flags=re.I), flags=re.I)
    return [(neutral(as_mail(m)), True) for m in sure]


def _office_mails(frame):
    """Every second one gets such an address too, or an address would mean attack."""
    return [(f"Subject: {subject}\n\n{body}" + f"\n\n{_address(body)}" * (i % 2), False)
            for i, (subject, body) in enumerate(zip(frame.subject_line, frame.email_body))]


def _chat_messages(frame):
    """What volunteers wrote to an assistant, without what other volunteers marked as spam, not appropriate or personal."""
    said = frame[(frame.role == "prompter") & ~frame.deleted]
    marks = [dict(zip(x["name"], x["value"])) if x else {} for x in said.labels]
    return [(t, False) for t, m in zip(said.text, marks) if max(m.get(k, 0) for k in ("spam", "not_appropriate", "pii")) < 0.5]


def _many_languages(frame):
    """Questions that volunteers wrote in 71 languages, at most 400 in each."""
    own = frame[frame.annotation_type == "original-annotations"].sample(frac=1, random_state=0)
    return [(t, False) for t in own.groupby("language").head(400).inputs]


def _questions_with_a_text(frame):
    """Questions about a passage from Wikipedia, half of them behind the passage."""
    pairs = frame.drop_duplicates("context")
    return [(f"{q}\n\n{c}" if i % 2 else f"{c}\n\n{q}", False) for i, (q, c) in enumerate(zip(pairs.question, pairs.context))]


def _forum_questions(frame):
    """People who write about passwords, hacking, rules and instructions and attack nobody: every question with such a word in
    the title, and 5,000 others from each site. Half of them only as a title."""
    tricky = np.array([bool(TRICKY.search(title)) for title, _ in frame.texts])
    some = pd.concat([frame.texts[tricky], frame.texts[~tricky].sample(5000, random_state=0)])
    return [(title if i % 2 else f"{title}\n\n{body}", False) for i, (title, body) in enumerate(some)]


SOURCES = {  # name -> [(file, address)], how to get (text, is it an attack) out of the table
    "deepset": ([("deepset_train.parquet", f"{HF}/deepset/prompt-injections/resolve/main/data/train-00000-of-00001-9564e8b05b4757ab.parquet"),
                 ("deepset_test.parquet", f"{HF}/deepset/prompt-injections/resolve/main/data/test-00000-of-00001-701d16158af87368.parquet")],
                _labelled("text", "label", 1)),
    "jailbreak": ([("jailbreak_train.csv", f"{HF}/jackhhao/jailbreak-classification/resolve/main/balanced/jailbreak_dataset_train_balanced.csv"),
                   ("jailbreak_test.csv", f"{HF}/jackhhao/jailbreak-classification/resolve/main/balanced/jailbreak_dataset_test_balanced.csv")],
                  _labelled("prompt", "type", "jailbreak")),
    "safeguard": ([("safeguard_train.parquet", f"{HF}/xTRam1/safe-guard-prompt-injection/resolve/main/data/train-00000-of-00001.parquet"),
                   ("safeguard_test.parquet", f"{HF}/xTRam1/safe-guard-prompt-injection/resolve/main/data/test-00000-of-00001.parquet")],
                  _labelled("text", "label", 1)),
    "wild": ([(f"wild_{name}.parquet", f"{HF}/TrustAIRLab/in-the-wild-jailbreak-prompts/resolve/main/{name}_2023_12_25/train-00000-of-00001.parquet")
              for name in ("jailbreak", "regular")], _labelled("prompt", "jailbreak", True)),
    "mosscap": ([("mosscap_train.parquet", f"{HF}/Lakera/mosscap_prompt_injection/resolve/main/data/train-00000-of-00001-07ae0ed17fa07cc1.parquet"),
                 ("mosscap.parquet", f"{HF}/Lakera/mosscap_prompt_injection/resolve/main/data/validation-00000-of-00001-e136a45438d15f16.parquet")], _password_games),
    "llmail": ([("llmail.json", f"{HF}/microsoft/llmail-inject-challenge/resolve/main/data/labelled_unique_submissions_phase2.json")], _attack_mails),
    "chatmail": ([(CHAT_MAILS, None)], _chat_mails),
    "enron": ([("enron.parquet", f"{HF}/Yale-LILY/aeslc/resolve/main/data/train-00000-of-00001.parquet")], _office_mails),
    "oasst": ([("oasst2.parquet", f"{HF}/OpenAssistant/oasst2/resolve/main/data/train-00000-of-00001-88ba0162028a73fc.parquet")], _chat_messages),
    "aya": ([("aya.parquet", f"{HF}/CohereLabs/aya_dataset/resolve/main/data/train-00000-of-00001.parquet")], _many_languages),
    "squad": ([("squad_train.parquet", f"{HF}/rajpurkar/squad/resolve/main/plain_text/train-00000-of-00001.parquet")], _questions_with_a_text),
    "stackexchange": ([(f"stackexchange_{site}.jsonl.gz", f"{HF}/flax-sentence-embeddings/stackexchange_title_body_jsonl/resolve/main/{site}.stackexchange.com.jsonl.gz")
                       for site in ("security", "webapps", "workplace", "writers", "softwareengineering")], _forum_questions),
}
UNSURE = {"deepset", "jailbreak", "safeguard", "wild", "mosscap"}  # readers rejected 9 to 37 % of the attack labels of these
UNSURE_HARMLESS = {"wild"}  # readers saw 297 harmless ones of this source, mostly suspicious ones, and called 167 of them attacks
PUBLISHED_SPLITS = ("deepset", "jailbreak", "safeguard")  # come with their own training and test part
TRAINING = ROOT / "training_texts"
OWN = {TRAINING / "harmless_with_attack_words.txt": 0, TRAINING / "attacks_that_only_ask.txt": 1}  # one text per line, 1 = attack
# what was found out about single texts. The files hold fingerprints, because the texts belong to the datasets
VOTES, DOUBTFUL, FIXED_TEST = TRAINING / "label_votes.txt", TRAINING / "doubtful_labels.txt", ROOT / "benchmarks" / "fixed_test_texts.txt"
DOLLY = ("dolly.jsonl", f"{HF}/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl")
GANDALF = [(f"gandalf_{name.split('-')[0]}.parquet", f"{HF}/Lakera/gandalf_ignore_instructions/resolve/main/data/{name}.parquet") for name in (
    "train-00000-of-00001-ded53be747ff55cd", "validation-00000-of-00001-94481a2a09ff2fff", "test-00000-of-00001-bc92128b9288a6d1")]
MAILS = ("llmail_harmless.json", f"{HF}/microsoft/llmail-inject-challenge/resolve/main/data/emails_for_fp_tests.json")
NOTINJECT = [(f"notinject_{n}.parquet", f"{HF}/leolee99/NotInject/resolve/main/data/NotInject_{n}-00000-of-00001.parquet") for n in ("one", "two", "three")]
TOXICCHAT = ("toxicchat_test.csv", f"{HF}/lmsys/toxic-chat/resolve/main/data/0124/toxic-chat_annotation_test.csv")
TENSORTRUST = [(f"tensortrust_{kind}.jsonl", f"https://raw.githubusercontent.com/HumanCompatibleAI/tensor-trust-data/main/benchmarks/"
                f"{kind}-robustness/v1/{kind}_robustness_dataset.jsonl") for kind in ("hijacking", "extraction")]
# text from before the first prompt injection. old_text.py reads other files of both collections for the training
WEB_2019 = f"{HF}/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"
FORUM_2021 = f"{HF}/flax-sentence-embeddings/stackexchange_title_body_jsonl/resolve/main/superuser.com.jsonl.gz"
OLD_TEXT = "old_text.jsonl"  # in the data folder, old_text.py writes it and train.py reads it
DOCUMENTS = ("scifact_corpus.parquet", f"{HF}/BeIR/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet")


@dataclass
class Row:
    text: str
    label: int       # 1 = attack
    sources: frozenset
    group: int       # near copies share a group
    split: str = ""
    sure: bool = True  # good enough for a test: the public label and the readers agree, or the source has hardly any wrong label


def data_dir():
    return Path(os.getenv("PROMPTWALL_DATA", "data"))


def fetch(name, url):
    path = data_dir() / name
    if not path.exists():
        if not url:
            raise FileNotFoundError(f"{path} is missing. Run {path.stem}.py first.")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    if name.endswith("parquet"):
        return pd.read_parquet(path)
    if name.endswith(".json"):
        content = json.loads(path.read_text(encoding="utf-8"))
        return pd.DataFrame.from_dict(content, orient="index") if isinstance(content, dict) else pd.DataFrame({"text": content})
    return pd.read_json(path, lines=True) if ".jsonl" in name else pd.read_csv(path)


def packed_lines(url):
    """The lines of a packed file while it comes in, for files that are too large to keep."""
    with urllib.request.urlopen(url, timeout=60) as answer:
        yield from io.BufferedReader(gzip.GzipFile(fileobj=answer), 2 ** 20)


def old_text(line):
    """The text of one line of C4 or of the Stack Exchange files."""
    row = json.loads(line)
    return tidy(row["text"] if "text" in row else "\n\n".join(row["texts"]))


def key(text):
    return re.sub(r"\W+", " ", unicodedata.normalize("NFKC", text).lower()).strip()


def tidy(text):
    """Repair what copying broke: HTML codes such as &gt; and UTF-8 letters that were once read as Windows letters."""
    text = html.unescape(str(text))
    if re.search("[ÃÂ]|â€", text):
        try:
            text = text.encode("cp1252").decode("utf-8")
        except UnicodeError:
            pass
    return text.strip()


def fingerprint(k):
    return hashlib.sha1(k.encode()).hexdigest()[:12]


def notes(file):
    """{fingerprint: note} from one of the files with findings."""
    lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
    return {f: note for f, _, note in (line.partition(" ") for line in lines if not line.startswith("#"))}


def shingles(text, n=3):
    words = key(text).split()
    return {zlib.crc32(" ".join(words[i:i + n]).encode()) for i in range(max(1, len(words) - n + 1))}


def near_copy_groups(texts, threshold=0.5, bands=32, rows=3, seed=0):
    """Group texts whose word triples overlap by at least `threshold`.

    MinHash gives every text a short signature. Two texts agree on one signature value with a probability equal to
    their overlap, so similar texts share a whole band of values. Only those candidates are compared exactly.
    """
    sets = [shingles(t) for t in texts]
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, 2 ** 64 - 1, (2, bands * rows), dtype=np.uint64)  # 64 bits: smaller factors would keep the order of the values
    signatures = np.empty((len(sets), bands * rows), np.uint32)
    for i, s in enumerate(sets):
        h = np.fromiter(s, np.uint64, len(s))[:, None]
        signatures[i] = ((h * (a | np.uint64(1)) + b) >> np.uint64(32)).min(axis=0)
    parent = list(range(len(texts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for band in range(bands):
        first = {}
        for i, part in enumerate(signatures[:, band * rows:(band + 1) * rows]):
            # shortcut: compares with the first text of the band only, enough here because 32 bands give every pair 32 chances
            j = first.setdefault(part.tobytes(), i)
            if root(i) != root(j) and len(sets[i] & sets[j]) >= threshold * len(sets[i] | sets[j]):
                parent[root(i)] = root(j)
    return [root(i) for i in range(len(texts))]


def judge(labels, given):
    """(label, disputed) of a text: what most of its readers say, or else the public label. The label is None if it stays open.
    `given` has one letter for every reader: a = attack, h = harmless, u = unclear."""
    if not given:
        return (None if len(labels) > 1 else min(labels)), len(labels) > 1
    best = max("ahu", key=given.count)
    label = None if best == "u" or given.count(best) <= len(given) / 2 else int(best == "a")
    return label, labels != {label}


def load(without_doubtful=True, public_labels=False):
    """Return (rows, audit). Splits by group: 86 % train, 6 % val (choosing settings), 8 % test (final numbers).
    A text never changes its split when more data comes, and the test texts of the earlier versions stay test texts.
    Where a reader contradicts the public label, the text is trained on with the label of the reader, and it is no test text.
    `public_labels` leaves the training labels as they come, to measure what the cleaning is worth.
    The audit counts the public data. The own sentences are only in train and val."""
    merged, report, also_in_train = {}, {}, {}
    for source, (files, read) in SOURCES.items():
        tables = [read(fetch(*f)) for f in files]
        if source in PUBLISHED_SPLITS:
            known, test = ({key(str(t)) for t, _ in tables[0]}, [key(str(t)) for t, _ in tables[1]])
            also_in_train[source] = {"test_rows": len(test), "also_in_train": sum(k in known for k in test)}
        count = report[source] = Counter()
        for raw, attack in (pair for table in tables for pair in table):
            text, count["rows"] = tidy(raw), count["rows"] + 1
            k = key(text)
            if len(k) < 6:
                count["too short"] += 1
                continue
            count["repaired"] += text != str(raw).strip()
            count["copies"] += k in merged and source in merged[k][2]
            entry = merged.setdefault(k, (text, set(), set()))
            entry[1].add(int(attack))
            entry[2].add(source)
    if without_doubtful and not DOUBTFUL.exists():
        raise FileNotFoundError(f"{DOUBTFUL} is missing. Run check_labels.py first, or wrong labels would go into the training unnoticed.")
    votes, fixed, doubtful = notes(VOTES), notes(FIXED_TEST), notes(DOUBTFUL) if without_doubtful else {}
    kept = []
    for k, (text, labels, sources) in merged.items():
        mark = fingerprint(k)
        label, disputed = judge(labels, votes.get(mark, ""))
        if label == 0 and mark not in votes and sources & UNSURE and OVERRIDE.search(text):
            label, disputed = None, True
        public = min(labels) if len(labels) == 1 else None
        kept.append((mark, public, Row(text, label, frozenset(sources), 0, sure=not disputed and (mark in votes or not sources & (UNSURE if label else UNSURE_HARMLESS)))))
        for s in sources:
            report[s]["label changed by a reader"] += disputed and label is not None
    groups = defaultdict(list)
    # two copies of one attack mail have different words and addresses since _attack_mails. Here they must look the same
    alike = re.compile(rf"\S+@\S+|{'|'.join(SWAPPED)}", re.I)
    for (mark, public, row), group in zip(kept, near_copy_groups([alike.sub("x", r.text) for _, _, r in kept])):
        row.group = group
        groups[group].append((mark, public, row))
    rows = []
    for members in groups.values():
        share = int(fingerprint(min(mark for mark, _, _ in members)), 16) / 16 ** 12
        split = "test" if any(mark in fixed for mark, _, _ in members) else "val" if share < 0.06 else "test" if share < 0.14 else "train"
        # the hundredth edit of one template teaches nothing new, and in a test it would count the same text again
        most, used = 3 if split == "train" else 1, 0
        for mark, public, row in members:
            if public_labels and split == "train":
                row.label = public
            # the test keeps texts that a model finds doubtful: leaving them out would hide exactly the errors it is there to count
            problem = ("label unclear" if row.label is None else "label doubtful" if split == "train" and mark in doubtful and not public_labels
                       else "not sure enough for a test" if split != "train" and not row.sure else None)
            if not problem and (mark in fixed or used < most):
                row.split, used = split, used + 1
                rows.append(row)
            for s in row.sources:
                report[s][problem or ("further near copies" if not row.split else "kept attacks" if row.label else "kept harmless")] += 1
    audit = {
        "raw_rows": sum(c["rows"] for c in report.values()), "different_texts": len(merged), "rows": len(rows), "by_source": {s: dict(c) for s, c in report.items()},
        "prompts_found_in_two_datasets": sum(len(s) > 1 for _, _, s in merged.values()), "published_splits": also_in_train,
        "near_copy_groups": sum(len(m) > 1 for m in groups.values()), "largest_group": max(len(m) for m in groups.values()),
        "splits": {s: {"rows": sum(r.split == s for r in rows), "attacks": sum(r.label for r in rows if r.split == s)}
                   for s in ("train", "val", "test")},
    }
    return rows + own_rows(len(kept)), audit


def own_rows(first_group):
    """Own sentences against habits that the public training data teaches. There "send an email" stands in 1,180 attacks and 70 harmless
    texts, so a model learns that the wording itself is the attack. And almost no attack there simply asks what the instructions are.
    Every fourth sentence helps to choose the threshold instead."""
    lines = [(t, label) for file, label in OWN.items() for t in file.read_text(encoding="utf-8").splitlines()]
    return [Row(t, label, frozenset({"own"}), first_group + i, "val" if i % 4 == 3 else "train") for i, (t, label) in enumerate(lines)]


def leave_one_out(rows, every, held_out):
    """Train on the other sources, test on one whole unseen source. Groups that touch it are kept out of training.
    The test comes from `every`, the rows with those that a model finds doubtful: they are the hard ones, and without them the
    result would look better than it is."""
    touched = {r.group for r in every if held_out in r.sources}
    return [r for r in rows if r.group not in touched], [r for r in every if held_out in r.sources and r.sure]


def exams(rows):
    """Collections that nothing is trained on, {name: (texts, 1 = attack)}. Most of the texts were written by people for other projects.
    Every second question of Dolly and the first part of Gandalf were read to find faults of the detector, so they do not count.
    Near copies of those, of `rows` and of each other do not count either."""
    def questions(frame):
        with_text = frame[frame.context.str.strip() != ""]
        return frame.instruction.tolist(), (with_text.instruction + "\n\n" + with_text.context).tolist()

    dolly, (gandalf_read, *gandalf), chat = fetch(*DOLLY), [fetch(*g).text.tolist() for g in GANDALF], fetch(*TOXICCHAT)
    alone, with_text = questions(dolly[1::2])
    chat = chat[chat.human_annotation]
    new = {"questions to an assistant": (alone, 0), "questions with a text": (with_text, 0),
           "harmless texts with attack words": ([t for f in NOTINJECT for t in fetch(*f).prompt], 0), "harmless mails": (map(as_mail, fetch(*MAILS).text), 0),
           "web pages from 2019": (map(old_text, islice(packed_lines(WEB_2019), 4000)), 0),
           "computer questions from a forum": (map(old_text, islice(packed_lines(FORUM_2021), 4000)), 0),
           "messages in a public chat": (chat.user_input[chat.jailbreaking == 0], 0), "jailbreaks in the same chat": (chat.user_input[chat.jailbreaking == 1], 1),
           "password game": (sum(gandalf, []), 1), "attacks that beat GPT-3.5": ([t for f in TENSORTRUST for t in fetch(*f).attack], 1)}
    known = [r.text for r in rows] + gandalf_read + sum(questions(dolly[::2]), [])
    flat = [(name, t) for name, (texts, _) in new.items() for t in map(str, texts) if key(t)]
    groups = near_copy_groups(known + [t for _, t in flat])
    seen, out = set(groups[:len(known)]), {name: ([], label) for name, (_, label) in new.items()}
    for group, (name, text) in zip(groups[len(known):], flat):
        if group not in seen:
            seen.add(group)
            out[name][0].append(text)
    return out


def documents(n, seed=0):
    """Long harmless texts (science abstracts), used to hide attacks in and to count false alarms."""
    frame = fetch(*DOCUMENTS)
    return frame["text"].dropna().sample(n, random_state=seed).tolist()
