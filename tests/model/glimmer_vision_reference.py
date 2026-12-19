#!/usr/bin/env python3
"""Compares the output of build/tests/vision for Muse Glimmer with MLX at fp32 and bf16.

  glimmer_vision_reference.py <model-dir> <picture> <out> [low|auto|high]

Needs a Python with mlx-vlm."""
import glob, inspect, json, sys
import mlx.core as mx
import numpy as np
from mlx.utils import tree_map
from mlx_vlm.models.muse_glimmer import vision
from mlx_vlm.models.muse_glimmer.config import ModelConfig
from mlx_vlm.models.muse_glimmer.muse_glimmer import Model
from mlx_vlm.models.muse_glimmer.processing_muse_glimmer import smart_resize

# The model was trained with rows and columns swapped in the learned positions.
# Older versions of mlx-vlm do not know that; only square pictures are right there.
positions = vision.PatchEmbedder._position_embeddings
if "int(width), int(height)" not in inspect.getsource(positions):
    vision.PatchEmbedder._position_embeddings = lambda self, grid: positions(self, [(t, w, h) for t, h, w in grid])


def patches(rgb, h, w):
    """What the tower takes, of h*14 lines of w*14 RGB values."""
    x = (rgb.reshape(h * 14, w * 14, 3).astype(np.float32) / 127.5 - 1).reshape(h, 14, w, 14, 3).transpose(0, 2, 4, 1, 3)
    return np.repeat(x[:, :, None], 2, axis=2).reshape(h * w, -1)


def main():
    from PIL import Image, ImageOps
    folder, picture, out = sys.argv[1:4]
    most = {"low": 512 * 512, "auto": 1536 * 1024, "high": 2048 * 2048}[sys.argv[4] if len(sys.argv) > 4 else "auto"]
    image = ImageOps.exif_transpose(Image.open(picture))
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    image = image.convert("RGB")
    height, width = smart_resize(image.height, image.width, 28, min(4096, most // 784))
    theirs = np.asarray(image.resize((width, height), Image.Resampling.LANCZOS))
    h, w = height // 14, width // 14

    ours = np.fromfile(out + ".rgb", np.uint8)
    assert ours.size == theirs.size, f"another size: {ours.size // 588} patches instead of {h}x{w}"
    levels = np.abs(ours.reshape(theirs.shape).astype(int) - theirs)
    print(f"{w // 2}x{h // 2} tokens. pixels: mean difference {levels.mean():.3f} of 255, worst {levels.max()}, {100 * (levels > 1).mean():.2f}% off by more than 1")

    weights = {}
    for f in glob.glob(folder + "/*.safetensors"):
        weights.update({k: v for k, v in mx.load(f).items() if k.startswith("vision_")})

    def tower(dtype, rgb):
        model = Model(ModelConfig.from_dict(json.load(open(folder + "/config.json"))))
        model.load_weights(list(weights.items()), strict=False)
        for part in (model.vision_tower, model.vision_adapter, model.vision_projection):
            part.update(tree_map(lambda p: p.astype(dtype), part.parameters()))
        return np.array(model._encode_image(mx.array(patches(rgb, h, w)), image_grid_thw=mx.array([[1, h, w]])).astype(mx.float32))

    def compare(name, a, b):
        cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        error = np.linalg.norm(a - b) / np.linalg.norm(b)
        print(f"{name:34} relative error {error:.5f}, cosine mean {cos.mean():.6f}, worst token {cos.min():.6f}")
        return error

    exact = tower(mx.float32, ours)
    error = compare("metalinfer against fp32", np.fromfile(out + ".f32", np.float32).reshape(-1, 6656), exact)
    compare("MLX bf16 against fp32", tower(mx.bfloat16, ours), exact)
    compare("their pixels against ours, fp32", tower(mx.float32, theirs), exact)
    sys.exit(int(error > 0.02))


if __name__ == "__main__":
    main()
