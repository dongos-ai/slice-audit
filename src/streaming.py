"""Bounded streaming for the pinned, untied Pythia-2.8B checkpoints.

After full file verification, validate the small member table without mapping
the payload. These checks are limited to the types in the pinned files.
Read one parameter at a time. No pickle fallback or remote model code.
"""

import json
from math import prod
import os
from pathlib import Path
import re
import struct


def _fields(entries):
    obj = dict(entries)
    if len(entries) != len(obj):
        raise ValueError("duplicate header field")
    return obj


def table(path):
    """Decode only the length and bounded header, checking every payload span."""
    widths = {"F16": 2, "F32": 4, "U8": 1, "BOOL": 1}
    with Path(path).open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("short tensor header length")
        length = struct.unpack("<Q", raw)[0]
        if not 2 <= length <= min(1_000_000, size - 8):
            raise ValueError("unexpected safetensors header size")
        data = f.read(length)
    if len(data) != length or not data.startswith(b"{"):
        raise ValueError("incomplete tensor header")
    mapping = json.loads(data.decode("utf-8"), object_pairs_hook=_fields)
    metadata = mapping.pop("__metadata__", {})
    if (
        not mapping
        or not isinstance(metadata, dict)
        or any(type(v) is not str for v in metadata.values())
    ):
        raise ValueError("empty weight table or invalid metadata")
    ranges = []
    for name, record in mapping.items():
        if (
            not name
            or not isinstance(record, dict)
            or set(record) != {"shape", "dtype", "data_offsets"}
        ):
            raise ValueError("malformed tensor entry")
        shape, dtype, span = record["shape"], record["dtype"], record["data_offsets"]
        if (
            not isinstance(shape, list)
            or len(shape) > 8
            or any(type(n) is not int or not 1 <= n <= size for n in shape)
            or type(dtype) is not str
            or dtype not in widths
            or not isinstance(span, list)
            or len(span) != 2
            or any(type(n) is not int for n in span)
            or span[1] - span[0] != widths[dtype] * prod(shape)
        ):
            raise ValueError("invalid tensor shape, type or span")
        ranges.append(span)
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError("overlapping or noncontiguous tensor payload")
        cursor = end
    if 8 + length + cursor != size:
        raise ValueError("unexpected tensor payload length")
    return 8 + length, mapping


def stream(path, device="cuda"):
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if (
        cfg.model_type != "gpt_neox"
        or cfg.tie_word_embeddings
        or cfg.hidden_size != 2560
        or cfg.num_hidden_layers != 32
    ):
        raise ValueError("only the pinned Pythia-2.8B architecture is supported")
    cfg.use_cache = False
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(
            cfg, dtype=torch.float16, attn_implementation="sdpa", trust_remote_code=False
        )
    src = path / "model.safetensors"
    offset, entries = table(src)
    pending = dict(model.named_parameters())
    # Early exports include deterministic mask and rotary buffers that this
    # Transformers release constructs from the configuration. None are learned.
    for extra in entries.keys() - pending.keys():
        if (
            re.fullmatch(
                r"gpt_neox\.layers\.(?:[0-9]|[12][0-9]|3[01])\.attention\.(?:bias|masked_bias|rotary_emb\.inv_freq)",
                extra,
            )
            is None
        ):
            raise ValueError("unexpected parameter " + extra)
    if pending.keys() - entries.keys():
        raise ValueError("missing learned parameters")
    dtype = torch.float16 if device == "cuda" else torch.float32
    with src.open("rb", buffering=0) as f:
        for key in sorted(pending, key=lambda name: entries[name]["data_offsets"][0]):
            meta = entries[key]
            start, end = meta["data_offsets"]
            param = pending[key]
            if (
                tuple(meta["shape"]) != tuple(param.shape)
                or meta["dtype"] != "F16"
                or end - start != 2 * param.numel()
                or not 0 < end - start <= 300_000_000
            ):
                raise ValueError("unexpected parameter layout " + key)
            buffer = bytearray(end - start)
            f.seek(offset + start)
            view = memoryview(buffer)
            while view:
                got = f.readinto(view)
                if not got:
                    raise EOFError(key)
                view = view[got:]
            layer, child = key.rsplit(".", 1)
            cpu = torch.frombuffer(buffer, dtype=torch.float16).reshape(param.shape)
            loaded = cpu.to(device=device, dtype=dtype, non_blocking=False)
            setattr(
                model.get_submodule(layer), child, torch.nn.Parameter(loaded, requires_grad=False)
            )
            del cpu, buffer, view, loaded
            # A file-cache hint on our own staging file. Correctness does not
            # depend on OS support, which varies across mounted filesystems.
            if hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(
                        f.fileno(), offset + start, end - start, os.POSIX_FADV_DONTNEED
                    )
                except OSError:
                    pass
    model.to(device)
    if any(p.is_meta for p in model.parameters()):
        raise ArithmeticError("unmaterialized layer")
    return model.eval()
