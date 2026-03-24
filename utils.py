from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class InferenceProfile:
    model_name: str = "unknown"
    d_model: int = 0
    n_layers: int = 0
    n_heads: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    d_ff: int = 0
    vocab_size: int = 0
    seq_len: int = 512
    batch_size: int = 1
    weight_dtype_bytes: float = 2
    kv_dtype_bytes: float = 2
    cold_cache: bool = True
    count_reuse: bool = False
    embedding_bytes: float = 0
    attn_q_bytes: float = 0
    attn_k_bytes: float = 0
    attn_v_bytes: float = 0
    attn_o_bytes: float = 0
    ffn_bytes: float = 0
    norm_bytes: float = 0
    lm_head_bytes: float = 0
    kv_cache_read_bytes: float = 0
    kv_cache_write_bytes: float = 0
    unique_param_bytes: float = 0
    weight_dtype_label: str = ""
    kv_dtype_label: str = ""
    ffn_detail: Optional[dict] = field(default=None, repr=False)
    notes: str = ""

    @property
    def attn_proj_bytes(self):
        return self.attn_q_bytes + self.attn_k_bytes + self.attn_v_bytes + self.attn_o_bytes

    @property
    def kv_cache_bytes(self):
        return self.kv_cache_read_bytes + self.kv_cache_write_bytes

    @property
    def weight_bytes(self):
        return (
            self.embedding_bytes
            + self.attn_proj_bytes
            + self.ffn_bytes
            + self.norm_bytes
            + self.lm_head_bytes
        )

    @property
    def total_bytes(self):
        return self.weight_bytes + self.kv_cache_bytes

    @property
    def bytes_per_token(self):
        return self.total_bytes

    def breakdown_dict(self):
        return {
            "Attn Q proj": self.attn_q_bytes,
            "Attn K proj": self.attn_k_bytes,
            "Attn V proj": self.attn_v_bytes,
            "Attn O proj": self.attn_o_bytes,
            "FFN": self.ffn_bytes,
            "Norms": self.norm_bytes,
            "LM head": self.lm_head_bytes,
            "KV cache read": self.kv_cache_read_bytes,
            "KV cache write": self.kv_cache_write_bytes,
        }


def _fmt_bytes(b: float):
    if b < 1024:
        return f"{b:.0f} B" if b == int(b) else f"{b:.1f} B"
    if b < 1024**2:
        return f"{b / 1024:.1f} KB"
    if b < 1024**3:
        return f"{b / 1024**2:.2f} MB"
    return f"{b / 1024**3:.2f} GB"


def print_profile(profile: InferenceProfile):
    bd = profile.breakdown_dict()
    total = profile.total_bytes
    lines = [
        "",
        f"  bytes_per_token_infer Breakdown  (seq_len={profile.seq_len})",
        "  " + "=" * 58,
        f"  {'Component':<22} {'Bytes':>12}  {'%':>6}   Bar",
        "  " + "-" * 58,
    ]
    max_val = max(bd.values()) if any(v > 0 for v in bd.values()) else 1
    bar_width = 20
    for name, val in bd.items():
        pct = (val / total * 100) if total > 0 else 0.0
        bar_len = int(val / max_val * bar_width) if max_val > 0 else 0
        bar = "\u2588" * bar_len
        lines.append(f"  {name:<22} {_fmt_bytes(val):>12}  {pct:5.1f}%   {bar}")
    lines.append("  " + "-" * 58)
    lines.append(f"  {'TOTAL (score)':<22} {_fmt_bytes(total):>12}  100.0%")
    lines.append("")
    lines.append("  Supplementary:")
    lines.append(f"    unique_param_bytes:     {_fmt_bytes(profile.unique_param_bytes)}")
    lines.append("")
    lines.append("  Assumptions:")
    lines.append(f"    batch={profile.batch_size}, single-token decode, seq_len={profile.seq_len}")
    cache_mode = "cold cache" if profile.cold_cache else "warm cache"
    reuse_mode = "tied weights counted once" if not profile.count_reuse else "tied weights counted per use"
    lines.append(f"    {cache_mode}, {reuse_mode}")
    wdt = profile.weight_dtype_label or f"{profile.weight_dtype_bytes}B"
    kdt = profile.kv_dtype_label or f"{profile.kv_dtype_bytes}B"
    lines.append(f"    weight dtype: {wdt} ({profile.weight_dtype_bytes}B), KV dtype: {kdt} ({profile.kv_dtype_bytes}B)")
    if profile.notes:
        lines.append(f"    notes: {profile.notes}")
    lines.append("")
    text = "\n".join(lines)
    print(text)
    return text


def count_parameters(model, count_zeros: bool = False):
    if count_zeros:
        return sum(p.numel() for p in model.parameters())
    return sum((p != 0).sum().item() for p in model.parameters())


def _module_bytes(module):
    return sum(p.numel() * p.element_size() for p in module.parameters(recurse=False))


def _unique_param_bytes(model):
    seen_ptrs = set()
    total = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total += p.numel() * p.element_size()
    return total


def _dtype_label(dtypes):
    if len(dtypes) == 1:
        return str(next(iter(dtypes))).replace("torch.", "")
    return "mixed(" + ", ".join(sorted(str(dtype).replace("torch.", "") for dtype in dtypes)) + ")"


def get_inference_profile(
    model,
    seq_len: int = 64,
    count_reuse: bool = False,
):
    d = model.embedding.embed.shape[1]
    V = model.embedding.embed.shape[0]
    L = len(model.layers)
    attn = model.layers[0].MultiheadSelfAttention
    h = attn.num_heads
    kv_h = h
    hd = attn.d_key
    d_ff = model.layers[0].MLP.linear1.weight.shape[0]
    param_dtypes = {p.dtype for p in model.parameters()}
    first_param = next(model.parameters())
    wb = first_param.element_size()
    kb = first_param.element_size()
    tied = model.deembedding.weight.data_ptr() == model.embedding.embed.data_ptr()
    embedding_bytes = 0 if tied and not count_reuse else d * model.embedding.embed.element_size()
    attn_q_bytes = sum(_module_bytes(layer.MultiheadSelfAttention.W_q) for layer in model.layers)
    attn_k_bytes = sum(_module_bytes(layer.MultiheadSelfAttention.W_k) for layer in model.layers)
    attn_v_bytes = sum(_module_bytes(layer.MultiheadSelfAttention.W_v) for layer in model.layers)
    attn_o_bytes = sum(_module_bytes(layer.MultiheadSelfAttention.W_o) for layer in model.layers)
    ffn_bytes = sum(_module_bytes(layer.MLP.linear1) + _module_bytes(layer.MLP.linear2) for layer in model.layers)
    norm_bytes = sum(
        _module_bytes(layer.RMSNorm1) + _module_bytes(layer.RMSNorm2) for layer in model.layers
    ) + _module_bytes(model.RMSNorm)
    lm_head_bytes = _module_bytes(model.deembedding)
    return InferenceProfile(
        model_name="baseline",
        d_model=d,
        n_layers=L,
        n_heads=h,
        n_kv_heads=kv_h,
        head_dim=hd,
        d_ff=d_ff,
        vocab_size=V,
        seq_len=seq_len,
        weight_dtype_bytes=wb,
        kv_dtype_bytes=kb,
        weight_dtype_label=_dtype_label(param_dtypes),
        kv_dtype_label=str(first_param.dtype).replace("torch.", ""),
        count_reuse=count_reuse,
        embedding_bytes=embedding_bytes,
        attn_q_bytes=attn_q_bytes,
        attn_k_bytes=attn_k_bytes,
        attn_v_bytes=attn_v_bytes,
        attn_o_bytes=attn_o_bytes,
        ffn_bytes=ffn_bytes,
        norm_bytes=norm_bytes,
        lm_head_bytes=lm_head_bytes,
        kv_cache_read_bytes=2 * kv_h * hd * seq_len * L * kb,
        kv_cache_write_bytes=2 * kv_h * hd * L * kb,
        unique_param_bytes=_unique_param_bytes(model),
    )


def print_model_summary(model):
    raw_model = model.module if hasattr(model, "module") else model
    if hasattr(raw_model, "_orig_mod"):
        raw_model = raw_model._orig_mod
    total_params = count_parameters(raw_model, count_zeros=True)
    nonzero_params = count_parameters(raw_model, count_zeros=False)
    print(f"  Total parameters:    {total_params:,}")
    print(f"  Non-zero parameters: {nonzero_params:,}")
    print_profile(get_inference_profile(raw_model))


def _merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _merge(dst[key], value)
        else:
            dst[key] = value
    return dst


def _load_dotenv(path: str = ".env") -> dict[str, str]:
    env_path = Path(path)
    if not env_path.exists():
        return {}
    env = {}
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip("\"'")
    return env


def load_config(path: str = "config.yaml", env_path: str = ".env") -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    env = _load_dotenv(env_path)
    cfg.setdefault("submission", {})
    if "WESFORMER_NAME" in env:
        cfg["submission"]["name"] = env["WESFORMER_NAME"]
    if "WESFORMER_API_KEY" in env:
        cfg["submission"]["api_key"] = env["WESFORMER_API_KEY"]
    return cfg
