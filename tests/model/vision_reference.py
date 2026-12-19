#!/usr/bin/env python3
"""Compares the output of build/tests/vision with MLX at fp32 and bf16.

  vision_reference.py <model-dir> <picture> <out> [low|auto|high]

Needs a Python with mlx-vlm and transformers."""
import glob, sys
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_map
from mlx_vlm.models.qwen3_vl.config import VisionConfig
from mlx_vlm.models.qwen3_vl.vision import VisionModel
from PIL import Image, ImageOps

model, picture, out = sys.argv[1:4]
most = {"low": 512 * 512, "auto": 1536 * 1024, "high": 2048 * 2048}[sys.argv[4] if len(sys.argv) > 4 else "auto"]

from transformers import Qwen2VLImageProcessorPil
processor = Qwen2VLImageProcessorPil(patch_size=16, merge_size=2, temporal_patch_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3,
                                     size={"shortest_edge": 65536, "longest_edge": most})
image = ImageOps.exif_transpose(Image.open(picture))
if image.mode in ("RGBA", "LA", "P"):
    image = image.convert("RGBA")
    image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
theirs = processor(images=[image.convert("RGB")], return_tensors="np")
_, h, w = (int(v) for v in theirs["image_grid_thw"][0])


def patches(rgb):
    x = rgb.astype(np.float32) / 127.5 - 1
    x = x.reshape(h // 2, 2, 16, w // 2, 2, 16, 3).transpose(0, 3, 1, 4, 6, 2, 5)   # rows, cols, 2, 2, rgb, 16, 16
    return np.repeat(x[:, :, :, :, :, None], 2, axis=5).reshape(h * w, -1)


ours = np.fromfile(out + ".rgb", np.uint8)
assert ours.size == h * w * 256 * 3, f"another size: {ours.size // 768} patches instead of {h}x{w}"
ours = patches(ours.reshape(h * 16, w * 16, 3))
levels = np.abs(ours - theirs["pixel_values"]) * 127.5
print(f"{w // 2}x{h // 2} tokens. pixels: mean difference {levels.mean():.3f} of 255, worst {levels.max():.0f}, {100 * (levels > 1.5).mean():.2f}% off by more than 1")

weights = {}
for f in glob.glob(model + "/*.safetensors"):
    weights.update({k[len("vision_tower."):]: v for k, v in mx.load(f).items() if k.startswith("vision_tower.")})


def tower(dtype, pixels):
    config = VisionConfig(model_type="qwen3_5_moe_vision", depth=27, hidden_size=1152, intermediate_size=4304, out_hidden_size=2048, num_heads=16,
                          patch_size=16, spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=2304, deepstack_visual_indexes=[])
    net = VisionModel(config)
    net.load_weights(list(weights.items()))
    net.update(tree_map(lambda p: p.astype(dtype), net.parameters()))
    grid = mx.array([[1, h, w]])
    x = net.patch_embed(mx.array(pixels).astype(dtype)) + net.fast_pos_embed_interpolate(grid).astype(dtype)
    turns = net.rot_pos_emb(grid).reshape(h * w, -1)
    ends = mx.array([0, h * w])
    for block in net.blocks:
        x = block(x, cu_seqlens=ends, rotary_pos_emb=turns)
    return np.array(net.merger(x).astype(mx.float32))


def compare(name, a, b):
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    print(f"{name:34} relative error {np.linalg.norm(a - b) / np.linalg.norm(b):.5f}, cosine mean {cos.mean():.6f}, worst token {cos.min():.6f}")
    return np.linalg.norm(a - b) / np.linalg.norm(b)


exact = tower(mx.float32, ours)
error = compare("metalinfer against fp32", np.fromfile(out + ".f32", np.float32).reshape(-1, 2048), exact)
compare("MLX bf16 against fp32", tower(mx.bfloat16, ours), exact)
compare("their pixels against ours, fp32", tower(mx.float32, theirs["pixel_values"]), exact)
sys.exit(int(error > 0.01))
