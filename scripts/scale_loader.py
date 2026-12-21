"""Bounded staging for the five verified, untied FP32 Pythia exports.

Call only after fetch_scale has checked all publisher file digests. The live
driver independently attests the resident FP16 bytes before scoring any item.
"""

from itertools import chain, groupby
from math import prod
from pathlib import Path
import sys

from scripts.scale_weights import _directory, _inventory

BLOCK_BYTES = 16 << 20


def _blocks(src, count, scratch):
    """Yield writable views of FP32 source bytes. Consume before advancing."""
    view = memoryview(scratch)
    if not 4 <= len(view) <= BLOCK_BYTES or len(view) % 4:
        raise ValueError("invalid FP32 read buffer")
    left = count * 4
    while left:
        chunk = view[:min(left, len(view))]
        pos = 0
        while pos < len(chunk):
            got = src.readinto(chunk[pos:])
            if not got:
                raise EOFError("short FP32 parameter read")
            pos += got
        yield chunk
        left -= len(chunk)


def _empty_model(path):
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, GPTNeoXForCausalLM

    cfg = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if cfg.model_type != "gpt_neox" or cfg.tie_word_embeddings or cfg.rope_scaling is not None:
        raise ValueError("expected untied GPT-NeoX with default rotary frequencies")
    cfg.use_cache = False
    # Include buffers so even the constructors for the two large embeddings
    # allocate directly on meta. Moving a newly registered parameter to meta
    # would first reserve its entire CPU storage on Windows.
    with init_empty_weights(include_buffers=True):
        model = AutoModelForCausalLM.from_config(
            cfg, dtype=torch.float16, attn_implementation="sdpa", trust_remote_code=False
        )
    if not isinstance(model, GPTNeoXForCausalLM) or set(dict(model.named_buffers())) != {
        "gpt_neox.rotary_emb.inv_freq"
    }:
        raise ValueError("unexpected GPT-NeoX buffers")
    # Transformers 4.57.1 computes this nonpersistent buffer in FP32. Rebuild
    # the module, including its original_inv_freq alias, outside meta.
    rotary = model.gpt_neox.rotary_emb
    model.gpt_neox.rotary_emb = type(rotary)(config=model.config, device="cpu")
    return model


def _load_parameter(src, shape, device, scratch):
    import torch

    tensor = torch.empty(shape, dtype=torch.float16, device=device)
    flat = tensor.view(-1)
    first = 0
    for raw in _blocks(src, flat.numel(), scratch):
        values = torch.frombuffer(raw, dtype=torch.float32).to(dtype=torch.float16)
        if not torch.isfinite(values).all().item():
            raise ValueError("nonfinite FP16 conversion")
        end = first + values.numel()
        flat[first:end].copy_(values, non_blocking=False)
        first = end
    return torch.nn.Parameter(tensor, requires_grad=False)


def load_scale(path, device):
    """HFLM loader callback. Never map a weights file or build a CPU state dict."""
    import torch

    if sys.byteorder != "little":
        raise ValueError("little-endian FP32 source required")
    path = Path(path)
    _directory(path)
    entries = _inventory(path)
    model = _empty_model(path)
    params = dict(model.named_parameters(remove_duplicate=False))
    if params.keys() != entries.keys() or len(set(map(id, params.values()))) != len(entries):
        raise ValueError("untied learned parameter inventory mismatch")
    for name, (_, _, shape) in entries.items():
        p = params[name]
        if not p.is_meta or list(p.shape) != shape or p.dtype != torch.float16:
            raise ValueError(f"unexpected empty parameter layout for {name}")

    size = min(BLOCK_BYTES, 4 * max(prod(shape) for _, _, shape in entries.values()))
    scratch = bytearray(size)
    names = sorted(entries, key=lambda key: entries[key][:2])
    for file, keys in groupby(names, key=lambda key: entries[key][0]):
        with file.open("rb", buffering=0) as src:
            for key in keys:
                _, offset, shape = entries[key]
                src.seek(offset)
                layer, child = key.rsplit(".", 1)
                param = _load_parameter(src, shape, device, scratch)
                setattr(model.get_submodule(layer), child, param)

    if any(x.is_meta for x in chain(model.parameters(), model.buffers())):
        raise ArithmeticError("unmaterialized parameter or buffer")
    model.to(device)
    rotary = model.gpt_neox.rotary_emb
    rotary.original_inv_freq = rotary.inv_freq
    return model.eval()
