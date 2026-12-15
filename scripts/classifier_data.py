import csv
import hashlib
import re
import shutil
import tarfile
import tempfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import urlopen

SMS_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SA_URL = "https://spamassassin.apache.org/old/publiccorpus/"
SA_ARCHIVES = (
    ("20030228_easy_ham", 0),
    ("20030228_easy_ham_2", 0),
    ("20030228_hard_ham", 0),
    ("20030228_spam", 1),
    ("20050311_spam_2", 1),
)
PHISH_URL = (
    "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/resolve/"
    "34085a032c123ca237f314a01a67909cdea35e34/Phishing_Email.csv"
)
NORMALIZE_SPACE = re.compile(r"\s+")
PLACEHOLDER = re.compile(r"^(?:empty|none|nan|null|n/a|no text|not available)?[\s.]*$", re.I)


@dataclass(frozen=True)
class Sample:
    source: str
    label: int
    text: str


class VisibleHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ignored = []
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        if tag == "body" and "head" in self.ignored:
            self.ignored.clear()
        elif tag in {"script", "style", "head"}:
            self.ignored.append(tag)
        elif tag in {"br", "p", "div", "td", "li", "tr", "hr"}:
            self.chunks.append(" ")

    def handle_endtag(self, tag):
        if self.ignored and self.ignored[-1] == tag:
            self.ignored.pop()
        elif tag in {"p", "div", "td", "li", "tr", "a", "span"}:
            self.chunks.append(" ")

    def handle_data(self, data):
        if not self.ignored:
            self.chunks.append(data)


def visible_html(text):
    parser = VisibleHTML()
    parser.feed(text)
    parser.close()
    return "".join(parser.chunks)


def decode_text(body):
    try:
        return body.get_content(errors="replace")
    except (LookupError, ValueError):
        return (body.get_payload(decode=True) or b"").decode("utf-8", errors="replace")


def email_body(raw):
    message = BytesParser(policy=policy.default).parsebytes(raw)
    body = message.get_body(preferencelist=("plain", "html"))
    if body is None:
        return ""
    text = decode_text(body)
    if body.get_content_type() == "text/plain" and not text.strip():
        html = message.get_body(preferencelist=("html",))
        if html is not None:
            return visible_html(decode_text(html))
    return visible_html(text) if body.get_content_type() == "text/html" else text


@contextmanager
def atomic_write(path):
    out = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".part",
                                      delete=False)
    temporary = Path(out.name)
    try:
        with out:
            yield out
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def download(cache, url):
    path = cache / url.rsplit("/", 1)[-1]
    if not path.exists():
        with atomic_write(path) as out, urlopen(url, timeout=60) as response:
            shutil.copyfileobj(response, out)
            length = response.headers.get("Content-Length")
            if length is not None and out.tell() != int(length):
                raise OSError(f"Incomplete download for {path.name}: expected {length} bytes, got {out.tell()}")
    return path


def load_samples(cache):
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}

    def fetch(url):
        path = download(cache, url)
        with path.open("rb") as f:
            paths[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
        return path

    samples = []
    with zipfile.ZipFile(fetch(SMS_URL)) as archive:
        lines = archive.read("SMSSpamCollection").decode("utf-8").splitlines()
        for line in filter(None, lines):
            label, text = line.split("\t", 1)
            samples.append(Sample("sms", {"ham": 0, "spam": 1}[label], text))
    for name, label in SA_ARCHIVES:
        with tarfile.open(fetch(f"{SA_URL}{name}.tar.bz2")) as archive:
            for member in sorted(archive.getmembers(), key=lambda m: m.name):
                if member.isfile() and re.match(r"^\d+\.[0-9a-f]{32}$", member.name.rsplit("/", 1)[-1]):
                    with archive.extractfile(member) as mail:
                        samples.append(Sample("spamassassin", label, email_body(mail.read())))
    csv.field_size_limit(32 * 1024 * 1024)
    with fetch(PHISH_URL).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            label = {"Safe Email": 0, "Phishing Email": 1}[row["Email Type"].strip()]
            text = row["Email Text"] or ""
            samples.append(Sample("phishing", label, text))
    return samples, paths


def deduplicate(samples, tokenizer, max_tokens):
    by_tokens = defaultdict(list)
    counts = Counter()
    cleaned = []
    for sample in samples:
        counts[sample.source, "raw"] += 1
        if len(sample.text) > 65_536:
            counts[sample.source, "character_capped"] += 1
        text = NORMALIZE_SPACE.sub(" ", unicodedata.normalize("NFKC", sample.text[:65_536])).strip()
        if PLACEHOLDER.fullmatch(text):
            counts[sample.source, "blank"] += 1
        else:
            cleaned.append(Sample(sample.source, sample.label, text))

    for start in range(0, len(cleaned), 256):
        batch = cleaned[start:start + 256]
        tokens = tokenizer(
            [s.text for s in batch], max_length=max_tokens, truncation=True,
            return_attention_mask=False,
        )["input_ids"]
        for row, ids in zip(batch, tokens, strict=True):
            by_tokens[tuple(ids)].append(row)

    retained = []
    for group in by_tokens.values():
        if len({row.label for row in group}) > 1:
            for row in group:
                counts[row.source, "conflicting"] += 1
            continue
        retained.append(group[0])
        for row in group[1:]:
            counts[row.source, "duplicate"] += 1
    return retained, {
        source: {category: counts[source, category]
                 for category in ("raw", "character_capped", "blank", "conflicting", "duplicate")}
        for source in sorted({row.source for row in samples})
    }
