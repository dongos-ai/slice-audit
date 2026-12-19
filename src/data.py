"""Pinned public inputs, translation-family splits, and overlap audit."""

import hashlib
import json
import shutil
import tarfile
import time
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LANGS = ("en-US", "de-DE", "es-ES", "fr-FR", "hi-IN", "ar-SA", "ja-JP", "ko-KR")
HF = "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/e8f8c211226b894fcb81acc59f3b34ba3efd5f42/"
DATA_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
HASH = {
    "massive.tar.gz": "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577",
    "model/config.json": "6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e",
    "model/model.safetensors": "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
    "model/special_tokens_map.json": "378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d",
    "model/tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
    "model/tokenizer_config.json": "5036ea374ffedd706e3bef33e2e0d6953cb868ef8a490e76e32ba0faa37a6b9b",
}


def verify(cache):
    (cache / "model").mkdir(parents=True, exist_ok=True)
    for rel, sha in HASH.items():
        file = cache / rel
        tmp = file.with_suffix(".part")
        p = file if file.exists() else tmp
        if p == tmp:
            link = DATA_URL if rel == "massive.tar.gz" else HF + file.name
            for n in range(3):
                try:
                    with (
                        urllib.request.urlopen(link, timeout=180) as source,
                        tmp.open("wb") as sink,
                    ):
                        shutil.copyfileobj(source, sink)
                    break
                except OSError:
                    if n == 2:
                        raise
                    time.sleep(n + 1)
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise RuntimeError(f"changed upstream data or incomplete input: {rel}")
        if p == tmp:
            tmp.replace(file)


def canonical(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


@dataclass
class Split:
    ids: np.ndarray
    language: np.ndarray
    label: np.ndarray
    texts: list
    removed: int


def load(cache, final=False):
    """Keep official ID families intact across splits. Discard repeated normalized text."""
    names = ["train", "dev"] + (["test"] if final else [])
    records = {s: [] for s in names}
    sources = {f"1.1/data/{lang}.jsonl": i for i, lang in enumerate(LANGS)}
    with tarfile.open(cache / "massive.tar.gz", mode="r|gz") as archive:
        for entry in archive:
            if entry.name not in sources:
                continue
            group = sources[entry.name]
            for raw in archive.extractfile(entry):
                row = json.loads(raw)
                if row["partition"] not in records:
                    continue
                assert row["locale"] == LANGS[group]
                records[row["partition"]].append((group, int(row["id"]), row["intent"], row["utt"]))
    labels = sorted({r[2] for r in records["train"]})
    assert len(labels) == 60
    seen_ids = set()
    seen_text = set()
    out = {}
    for key in names:
        rows = sorted(records[key])
        ids = {r[1] for r in rows}
        if seen_ids & ids:
            raise ValueError("translation ID crosses a split")
        seen_ids.update(ids)
        if len(rows) != len(LANGS) * {"train": 11514, "dev": 2033, "test": 2974}[key]:
            raise ValueError(f"bad split size {key} {len(rows)}")
        keep = []
        for lang, uid, label, txt in rows:
            token = canonical(txt)
            if not token or token in seen_text:
                continue
            # Within a split repeated texts still count as separate benchmark rows.
            keep.append((lang, uid, labels.index(label), txt))
        seen_text.update(canonical(txt) for _, _, _, txt in rows)
        group, uid, label, txt = zip(*keep)
        out[key] = Split(
            np.asarray(uid), np.asarray(group), np.asarray(label), list(txt), len(rows) - len(keep)
        )
    return out, labels


def training_masks(ids):
    # A seeded partition by utterance ID keeps all translations in one stream.
    keys = np.random.default_rng(9103).permutation(np.unique(ids))
    update = np.isin(ids, keys[: len(keys) // 4])
    return ~update, update


if __name__ == "__main__":
    import sys

    verify(Path(sys.argv[1]))
