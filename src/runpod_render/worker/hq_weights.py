"""Weights of the realistic / 2K workflow, laid out under one root (HQ_ROOT; the Modal Volume's /cache).

    regen2k/   Open-H3-Regenerate-2K (NVlabs/Sana download.py): base_model/ (MiniMax-H3 diffusers, 6818f6c),
               lora/, latent_upsampler/                                                              ~157 GB
    h3sing/    the MiniMax-H3 Ref2VA pipeline with Singularity v2 converted to the diffusers layout as
               transformer_ref/; text encoder, tokenizer, processor, VAE and scheduler linked from
               regen2k/base_model, audio VAE / scheduler and the modular index from MiniMax-H3 42ed227    ~62 GB
    loras/     fal's MiniMax-H3 Realism People LoRA

`prepare(root, code, what)` fills them (CPU is enough; ~45 min for everything). Heavy imports are lazy.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from .hq_generator import REALISM_LORA, REGEN2K_DIR, SINGULARITY_DIR

MINIMAX_REPO, MINIMAX_REV = "MiniMaxAI/MiniMax-H3", "42ed227ee7df40d41602854ae760620d6eb651fe"
REALISM_REPO = "fal/MiniMax-H3-Realism-People-LoRA"
SING_REPO, SING_REV = "WarmBloodAban/Minimax-h3_Singularity", "1259cf16cd0b655ba691a32fb46a409142762972"
SING_FILE = "Minimax-h3_Singularity_ref2va_v2_bf16.safetensors"
# Components h3sing shares with regen2k/base_model (the same MiniMax-H3 files; checked by sha256).
SHARED = ["text_encoder", "tokenizer", "processor", "vae", "scheduler"]
STEPS = ("regen2k", "realism", "singularity")


def prepare(root: Path, code: Path, what: str = "all") -> dict:
    steps = STEPS if what == "all" else (what,)
    report = {}
    for step in steps:
        if step == "regen2k":
            report[step] = _regen2k(root, code)
        elif step == "realism":
            report[step] = _realism(root)
        elif step == "singularity":
            report[step] = _singularity(root)
        else:
            raise ValueError(f"unknown step {step}; one of {STEPS} or all")
    return report


def check(root: Path) -> dict:
    """What a worker needs, present or not (cheap: no file is read)."""
    need = {
        "regen2k transformer": root / REGEN2K_DIR / "base_model" / "transformer",
        "regen2k LoRA": root / REGEN2K_DIR / "lora" / "open_h3_regenerate_2k_lora.safetensors",
        "latent upsampler": root / REGEN2K_DIR / "latent_upsampler",
        "realism LoRA": root / REALISM_LORA,
        "singularity transformer": root / SINGULARITY_DIR / "transformer_ref"
        / "diffusion_pytorch_model.safetensors.index.json",
        "singularity index": root / SINGULARITY_DIR / "modular_model_index.json",
    }
    need |= {f"singularity {d}": root / SINGULARITY_DIR / d for d in SHARED + ["audio_vae", "audio_scheduler"]}
    return {name: path.exists() for name, path in need.items()}


def _regen2k(root: Path, code: Path) -> dict:
    weights = root / REGEN2K_DIR
    subprocess.run([sys.executable, "download.py", "--weights", str(weights)], cwd=code, check=True)
    # download.py's "*.json" pattern fetches base_model/modular_model_index.json in its Hub form, which offline
    # loads the text encoder as None: point it at the local copy again.
    sys.path.insert(0, str(code))
    import download

    download.localize_text_encoder(weights / "base_model")
    return {"path": str(weights)}


def _realism(root: Path) -> dict:
    from huggingface_hub import hf_hub_download

    name = Path(REALISM_LORA).name
    path = hf_hub_download(REALISM_REPO, name, local_dir=str(root / Path(REALISM_LORA).parent))
    return {"path": path}


def _point_index_at(index_path: Path, folder: Path) -> None:
    """Every component of a modular index loads from `folder` (offline, no Hub lookups)."""
    index = json.loads(index_path.read_text())
    for entry in index.values():
        if isinstance(entry, list) and len(entry) == 3 and isinstance(entry[2], dict):
            entry[2].update(pretrained_model_name_or_path=str(folder), revision=None)
    index_path.write_text(json.dumps(index, indent=2))


def _singularity(root: Path) -> dict:
    from huggingface_hub import hf_hub_download, snapshot_download

    out = root / SINGULARITY_DIR
    out.mkdir(parents=True, exist_ok=True)
    snapshot_download(MINIMAX_REPO, revision=MINIMAX_REV, local_dir=str(out),
                      allow_patterns=["audio_vae/*", "audio_scheduler/*", "modular_model_index.json"])
    _point_index_at(out / "modular_model_index.json", out)
    for d in SHARED:
        link = out / d
        if not link.exists():
            link.symlink_to(root / REGEN2K_DIR / "base_model" / d, target_is_directory=True)
    # The base Ref2VA transformer, only to check the conversion against; removed afterwards.
    base = root / "_minimax_transformer_ref"
    snapshot_download(MINIMAX_REPO, revision=MINIMAX_REV, local_dir=str(base), allow_patterns=["transformer_ref/*"])
    raw = hf_hub_download(SING_REPO, SING_FILE, revision=SING_REV, local_dir=str(root / "_singularity_raw"))
    try:
        report = convert_singularity(Path(raw), base / "transformer_ref", out / "transformer_ref")
    finally:
        shutil.rmtree(base, ignore_errors=True)
        shutil.rmtree(root / "_singularity_raw", ignore_errors=True)
    (out / "conversion_report.json").write_text(json.dumps(report, indent=1))
    return report


def convert_singularity(raw: Path, base_dir: Path, out_dir: Path) -> dict:
    """ComfyUI-layout Singularity -> diffusers transformer_ref, checked tensor by tensor against the base H3 Ref2VA
    transformer: a fine-tune keeps every weight close to its base (cosine near 1), so a low cosine means a wrong
    mapping. The renames follow diffusers' scripts/convert_minimax_h3_to_diffusers.py; the fused qkv row order is
    decided on the first block by which order matches the base (Singularity v2: contiguous)."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(base_dir / "config.json", out_dir / "config.json")
    base_files = {}
    for shard in sorted(base_dir.glob("*.safetensors")):
        handle = safe_open(str(shard), "pt")
        for key in handle.keys():  # noqa: SIM118 - safe_open handles are not iterable
            base_files[key] = handle
    heads, head_dim = 56, 128

    def interleaved(w):  # raw H3 shards store qkv per head: [h0 q k v, h1 q k v, ...]
        g = w.reshape(heads, 3 * head_dim, w.shape[1])
        return torch.cat([t.reshape(heads * head_dim, w.shape[1]) for t in g.split(head_dim, dim=1)], dim=0)

    def rename(k):
        if k.startswith("token_refiner.blocks."):
            k = k.replace("token_refiner.blocks.", "token_refiner.refiner_blocks.", 1)
        elif k.startswith("blocks."):
            k = k.replace("blocks.", "transformer_blocks.", 1)
        for a, b in [("time_embedder.proj_in.", "time_embedder.linear_1."),
                     ("time_embedder.proj_out.", "time_embedder.linear_2."), ("video_patch_proj.", "proj_in."),
                     ("audio_patch_proj.", "audio_proj_in."), ("condition_proj.", "context_embedder."),
                     ("final_layer.norm.", "norm_out.norm."), ("final_layer.adaln_proj.linear.", "norm_out.linear."),
                     ("final_layer.video_out.", "proj_out."), ("final_layer.audio_out.", "audio_proj_out."),
                     (".attn.q_norm.", ".attn.norm_q."), (".attn.k_norm.", ".attn.norm_k."),
                     (".attn.out_proj.", ".attn.to_out.0."), (".mlp.fc2.", ".ff.net.2.")]:
            k = k.replace(a, b)
        return k

    def cosine(a, b):
        a, b = a.float().flatten(), b.float().flatten()
        return float(a @ b / (a.norm() * b.norm() + 1e-12)), float((a - b).norm() / (b.norm() + 1e-12))

    qkv_order, scores, stats, buffer, size, shards, weight_map = None, {}, {}, {}, 0, [], {}

    def flush():
        nonlocal buffer, size
        if buffer:
            name = f"diffusion_pytorch_model-{len(shards) + 1:05d}.safetensors"
            save_file(buffer, str(out_dir / name), metadata={"format": "pt"})
            weight_map.update({k: name for k in buffer})
            shards.append(name)
            buffer, size = {}, 0

    with safe_open(str(raw), "pt") as src:
        for source in sorted(src.keys()):
            k = source.removeprefix("model.diffusion_model.")
            if k == "rope.inv_freq":
                continue
            w = src.get_tensor(source)
            target = rename(k)
            if target.endswith(".attn.qkv_proj.weight"):
                prefix = target.removesuffix("qkv_proj.weight")
                if qkv_order is None:
                    q_base = base_files[prefix + "to_q.weight"].get_tensor(prefix + "to_q.weight")
                    scores = {"contiguous": cosine(w.chunk(3)[0], q_base)[0],
                              "interleaved": cosine(interleaved(w).chunk(3)[0], q_base)[0]}
                    qkv_order = max(scores, key=scores.get)
                if qkv_order == "interleaved":
                    w = interleaved(w)
                pairs = [(prefix + n + ".weight", t.contiguous()) for n, t in zip(("to_q", "to_k", "to_v"), w.chunk(3))]
            elif target.endswith(".mlp.fc1.weight"):  # [gate; value] -> diffusers SwiGLU's [value; gate]
                gate, value = w.chunk(2)
                pairs = [(target.replace(".mlp.fc1.weight", ".ff.net.0.proj.weight"),
                          torch.cat([value, gate]).contiguous())]
            else:
                pairs = [(target, w)]
            for name, tensor in pairs:
                if name not in base_files:
                    raise KeyError(f"{source} -> {name}: not in the base transformer_ref")
                base = base_files[name].get_tensor(name)
                if tuple(base.shape) != tuple(tensor.shape):
                    raise ValueError(f"{name}: shape {tuple(tensor.shape)} vs base {tuple(base.shape)}")
                stats[name] = cosine(tensor, base)
                buffer[name] = tensor.to(base.dtype)
                size += tensor.numel() * base.element_size()
            if size >= 5 * 2**30:
                flush()
    flush()
    missing = sorted(set(base_files) - set(weight_map))
    if missing:
        raise KeyError(f"base keys Singularity does not provide: {missing[:20]} ({len(missing)})")
    (out_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": sum((out_dir / s).stat().st_size for s in shards)}, "weight_map": weight_map}))
    worst = sorted(stats.items(), key=lambda kv: kv[1][0])[:8]
    report = {"tensors": len(stats), "qkv_order": qkv_order, "qkv_order_scores": scores,
              "min_cosine": worst[0][1][0], "worst": [(k, round(c, 4), round(r, 4)) for k, (c, r) in worst],
              "mean_rel_diff": round(sum(r for _, r in stats.values()) / len(stats), 4), "shards": len(shards)}
    if report["min_cosine"] < 0.9:
        raise ValueError(f"Singularity does not match the base transformer_ref closely: {report}")
    return report
