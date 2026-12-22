# Compares the output of build/tests/draft with MLX at fp32, in a Python that has dflash-mlx:
#   python3 tests/model/draft_reference.py <draft-model-dir> <out>
import json
import sys

import mlx.core as mx
import numpy as np
from dflash_mlx.model import DFlash2DraftModel, DFlashDraftModelArgs

directory, path = sys.argv[1:3]
config = json.load(open(directory + "/config.json"))
config["num_target_layers"] = config.get("num_target_layers") or 40
model = DFlash2DraftModel(DFlashDraftModelArgs.from_dict(config))
weights = model.sanitize(mx.load(directory + "/model.safetensors"))
if config.get("quantization"):
    import mlx.nn as nn
    nn.quantize(model, 64, config["quantization"]["bits"], class_predicate=lambda p, m: p + ".scales" in weights)
model.load_weights([(k, v if v.dtype == mx.uint32 else v.astype(mx.float32)) for k, v in weights.items()])

data, hidden, context, chunk = np.fromfile(path, np.float32), config["hidden_size"], 2600, 512
taps, at = [], 0
for first in range(0, context, chunk):
    n = min(chunk, context - first)
    taps.append(data[at : at + 5 * n * hidden].reshape(5, n, hidden).transpose(1, 0, 2).reshape(n, -1))
    at += 5 * n * hidden
start, end = data[at : at + 8 * hidden].reshape(1, 8, hidden), data[at + 8 * hidden :].reshape(8, hidden)
want = np.array(model(noise_embedding=mx.array(start), target_hidden=mx.array(np.concatenate(taps)[None])))[0]
for t in range(8):
    print(f"token {t}: relative error {np.linalg.norm(end[t] - want[t]) / np.linalg.norm(want[t]):.4f}")
