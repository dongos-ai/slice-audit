"""Real model updates with an immutable eleven-layer encoder prefix."""

from __future__ import annotations

import copy
import numpy as np
import torch
from torch import nn
from tokenizers import Tokenizer
from transformers import AutoModel

from .data import training_masks

WIDTH = 32
BATCH = 128
BASE_SEED = 80031


def configure():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    torch.manual_seed(BASE_SEED)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def tokenize(tokenizer, texts, device):
    encoded = tokenizer.encode_batch(texts)
    ids = torch.tensor([x.ids for x in encoded], dtype=torch.long, device=device)
    mask = torch.tensor([x.attention_mask for x in encoded], dtype=torch.long, device=device)
    return ids, mask


class Tail(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block
        self.classify = nn.Sequential(nn.LayerNorm(384), nn.Dropout(0.1), nn.Linear(384, 60))

    def forward(self, h, mask):
        bias = (1 - mask[:, None, None, :].float()) * torch.finfo(h.dtype).min
        h = self.block(h, attention_mask=bias)[0]
        pooled = (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.classify(pooled)


class Encoder:
    def __init__(self, folder, device):
        self.device = device
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=WIDTH)
        self.tokenizer.enable_padding(
            length=WIDTH, pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>"
        )
        # Eager attention on both paths so split-vs-whole equivalence is testable.
        net = (
            AutoModel.from_pretrained(folder, local_files_only=True, attn_implementation="eager")
            .to(device)
            .eval()
        )
        if net.config.num_hidden_layers != 12 or net.config.hidden_size != 384:
            raise ValueError("unexpected encoder")
        ids, mask = tokenize(
            self.tokenizer, ["turn down the music", "pon una alarma", "알람을 취소해 줘"], device
        )
        with torch.no_grad():
            expected = net(input_ids=ids, attention_mask=mask).last_hidden_state
            self.tail = Tail(net.encoder.layer[-1]).to(device).eval()
            net.encoder.layer = net.encoder.layer[:-1]
            self.net = net.requires_grad_(False)
            x = self.prefix(ids, mask)
            out = self.tail.block(
                x, attention_mask=(1 - mask[:, None, None, :].float()) * torch.finfo(x.dtype).min
            )[0]
            torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
            self.max_diff = float((expected - out).abs().max())

    def prefix(self, ids, mask):
        return self.net(input_ids=ids, attention_mask=mask).last_hidden_state

    @torch.no_grad()
    def cache(self, split):
        n = len(split.ids)
        states = torch.empty((n, WIDTH, 384), device=self.device)
        masks = torch.empty((n, WIDTH), device=self.device, dtype=torch.long)
        labels = torch.as_tensor(split.label, dtype=torch.long, device=self.device)
        for i in range(0, n, BATCH):
            ids, m = tokenize(self.tokenizer, split.texts[i : i + BATCH], self.device)
            states[i : i + BATCH] = self.prefix(ids, m)
            masks[i : i + BATCH] = m
        return states, masks, labels


@torch.inference_mode()
def predict(tail, cache):
    h, m, _ = cache
    tail.eval()
    return (
        torch.cat([tail(h[i : i + BATCH], m[i : i + BATCH]) for i in range(0, len(h), BATCH)])
        .cpu()
        .numpy()
    )


def learn(initial, cache, indices, seed, lr, head_lr):
    torch.manual_seed(seed)
    tail = copy.deepcopy(initial).train()
    h, m, y = cache
    opt = torch.optim.AdamW(
        [
            {"params": tail.block.parameters(), "lr": lr},
            {"params": tail.classify.parameters(), "lr": head_lr},
        ],
        weight_decay=0.01,
        foreach=False,
    )
    idx = torch.as_tensor(indices, dtype=torch.long, device=h.device)
    losses = []
    for sample in idx.split(BATCH):
        opt.zero_grad(set_to_none=True)
        out = tail(h[sample], m[sample])
        loss = nn.functional.cross_entropy(out, y[sample])
        loss.backward()
        nn.utils.clip_grad_norm_(tail.parameters(), 1.0)
        opt.step()
        losses.append(loss.detach())
    losses = torch.stack(losses).cpu().numpy()
    if not np.isfinite(losses).all():
        raise ArithmeticError("nonfinite training loss")
    return tail.eval(), losses


def reference(initial, features, split, seed=BASE_SEED):
    fit, _ = training_masks(split.ids)
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.permutation(np.flatnonzero(fit)) for _ in range(2)])
    return learn(initial, features, idx, seed, 4e-5, 0.0025)


def update(reference, features, split, seed, focus, share, steps, lr, domain_mask=None):
    _, update = training_masks(split.ids)
    rng = np.random.default_rng(seed)
    broad = rng.choice(np.flatnonzero(update), BATCH * steps)
    focused = (split.language == focus) if domain_mask is None else domain_mask
    local = rng.choice(np.flatnonzero(update & focused), BATCH * steps)
    idx = np.where(rng.random(BATCH * steps) < share, local, broad)
    return learn(reference, features, idx, seed, lr, lr * 20)
