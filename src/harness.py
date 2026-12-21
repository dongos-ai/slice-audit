"""On-demand multiple-choice evaluation using EleutherAI's real LM interface.

The audit asks for question IDs. A question always uses the identical batch of
its own choices, even in a census. No scored request is shared across runs.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class Question:
    key: str
    prompt: str
    choices: tuple
    label: int


def suite(cache, split):
    import pyarrow.parquet as pq

    groups = ("ARC-Challenge", "ARC-Easy")
    items = []
    sizes = []
    for g in groups:
        rows = pq.read_table(cache / g / (split + "-00000-of-00001.parquet")).to_pylist()
        sizes.append(len(rows))
        for row in rows:
            labels = row["choices"]["label"]
            answers = tuple(row["choices"]["text"])
            if (
                len(set(labels)) != len(labels)
                or not 2 <= len(answers) <= 8
                or not all(answers)
                or len(labels) != len(answers)
            ):
                raise ValueError("invalid answer choices")
            items.append(
                Question(
                    g + "/" + row["id"],
                    "Question: " + row["question"] + "\nAnswer:",
                    answers,
                    labels.index(row["answerKey"]),
                )
            )
    if len({q.key for q in items}) != len(items):
        raise ValueError("duplicate identities")
    fingerprint = sha256(json.dumps([vars(q) for q in items], sort_keys=True).encode()).hexdigest()
    return items, sizes, groups, fingerprint


def local_model(path, device, loader="stream"):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from lm_eval.models.huggingface import HFLM

    torch.manual_seed(413108)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False, use_fast=True
    )
    if loader == "stream":
        from .streaming import stream

        model = stream(path, device)
    elif callable(loader):
        model = loader(path, device)
    elif loader == "hf":
        model = AutoModelForCausalLM.from_pretrained(
            str(path),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            device_map={"": device},
            dtype=torch.float16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
    else:
        raise ValueError("unknown local weight reader")
    model.eval()
    model.config.use_cache = False
    return HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=8,
        device=device,
        softmax_dtype="float32",
        logits_cache=False,
        add_bos_token=False,
    )


def evaluate_question(lm, item, idx):
    from lm_eval.api.instance import Instance

    requests = [
        Instance(
            request_type="loglikelihood",
            doc={},
            arguments=(item.prompt, " " + choice),
            idx=j,
            metadata=("slice_arc", int(idx), 1),
        )
        for j, choice in enumerate(item.choices)
    ]
    replies = lm.loglikelihood(requests, disable_tqdm=True)
    values = np.array([reply[0] for reply in replies], dtype=float)
    if len(values) != len(requests) or not np.isfinite(values).all():
        raise ArithmeticError("missing or non-finite lm-eval likelihood")
    scores = values / np.array(list(map(len, item.choices)))
    order = np.argsort(-scores, kind="stable")
    return int(order[0]), float(scores[order[1]] - scores[order[0]]), values


def check_tokenization(lm, items):
    """Check every continuation for prefix drift and silent context truncation."""
    longest = 0
    for item in items:
        # HFLM moves trailing spaces from the prompt to the target. The fixed
        # ARC format uses no trailing spaces and puts one before the answer.
        if not item.prompt or item.prompt[-1].isspace():
            raise ValueError("noncanonical prompt")
        rows = lm.tokenizer(
            [item.prompt] + [item.prompt + " " + c for c in item.choices],
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )["input_ids"]
        source = rows[0]
        if (
            not source
            or len(rows) != 1 + len(item.choices)
            or any(
                x[: len(source)] != source or not len(source) < len(x) <= lm.max_length
                for x in rows[1:]
            )
        ):
            raise ValueError(f"ambiguous continuation or excessive length for {item.key}")
        longest = max(longest, max(map(len, rows)))
    return longest


class LiveChoices:
    def __init__(self, lm, items):
        self.lm = lm
        self.items = items
        self.pred = np.full(len(items), -1, dtype=np.int16)
        self.risk = np.full(len(items), np.nan)
        self.ms = np.full(len(items), np.nan)
        self.calls = 0
        self.choices = 0

    def __call__(self, ids):
        answers = []
        for idx in ids:
            if idx < 0 or idx >= len(self.items) or self.pred[idx] != -1:
                raise ValueError("invalid or duplicate question")
            t = perf_counter()
            q = self.items[idx]
            pred, risk, _ = evaluate_question(self.lm, q, idx)
            self.ms[idx] = 1000 * (perf_counter() - t)
            self.pred[idx] = pred
            self.risk[idx] = risk
            answers.append(pred != q.label)
            self.calls += 1
            self.choices += len(q.choices)
        return np.array(answers, dtype=bool)


def direct(lm, item):
    """Independent gather of answer-token log probabilities on a padded batch."""
    import torch

    tok = lm.tokenizer
    source = tok.encode(item.prompt, add_special_tokens=False)
    rows = [
        tok.encode(item.prompt + " " + option, add_special_tokens=False) for option in item.choices
    ]
    if any(x[: len(source)] != source or not len(source) < len(x) <= lm.max_length for x in rows):
        raise ValueError("ambiguous continuation or context too long")
    lengths = [len(x) for x in rows]
    width = max(lengths) - 1
    inp = torch.tensor(
        [ids[:-1] + [0] * (width - len(ids) + 1) for ids in rows],
        dtype=torch.long,
        device=lm.device,
    )
    with torch.inference_mode():
        logits = lm.model(input_ids=inp, use_cache=False).logits
        probs = logits.float().log_softmax(-1)
        out = []
        for j, ids in enumerate(rows):
            target = torch.tensor(ids[len(source) :], device=lm.device)
            part = probs[j, len(source) - 1 : len(ids) - 1]
            out.append(float(part.gather(1, target[:, None]).sum().cpu()))
        return np.array(out)
