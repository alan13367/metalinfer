"""Compares the logits of `metalinfer force` with MLX for Muse Glimmer.

    metalinfer force ids.txt out.txt 8 --model MODEL
    python glimmer_reference.py MODEL ids.txt out.txt [more outputs...] [--bf16] [--pixels=p.rgb,57x32]

Needs mlx-vlm. MLX runs at fp32 unless --bf16 is given. ids.txt holds the prompt
and the continuation, one line each, separated by commas. --pixels is for a prompt
with a picture: what build/tests/vision wrote for it, and its size in tokens.
"""
import sys
from pathlib import Path

import mlx.core as mx
import mlx.utils
from mlx_vlm.utils import load_model

args = [a for a in sys.argv[1:] if not a.startswith("--")]
model = load_model(Path(args[0]), lazy=True)
if "--bf16" not in sys.argv:
    model.update(mlx.utils.tree_map(lambda a: a.astype(mx.float32) if a.dtype == mx.bfloat16 else a, model.parameters()))
text = model.language_model
pixels = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--pixels=")), None)
prompt, reply = ([int(i) for i in line.split(",")] for line in open(args[1]).read().split("\n")[:2])
ids = mx.array([prompt + reply[:-1]])
embeddings = None
if pixels:
    import numpy as np
    from glimmer_vision_reference import patches
    path, size = pixels.rsplit(",", 1)
    w, h = (int(n) * 2 for n in size.split("x"))
    seen = mx.array(patches(np.fromfile(path, np.uint8), h, w))
    embeddings = model.get_input_embeddings(ids, pixel_values=seen, image_grid_thw=mx.array([[1, h, w]])).inputs_embeds
    mx.eval(embeddings)
    model.vision_tower = model.vision_adapter = model.vision_projection = None   # 8 GB
hidden = text.model(ids, inputs_embeds=embeddings)[:, len(prompt) - 1:]
mx.eval(hidden)
logits = text.lm_head(hidden) * text.output_multiplier
logits = (mx.tanh(logits / text.final_logit_softcapping) * text.final_logit_softcapping)[0].astype(mx.float32)
logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
mx.eval(logits, logp)

for path in args[2:]:
    rows = [[(int(i), float(v)) for i, v in (e.split(":") for e in line.split())] for line in open(path)]
    assert len(rows) == logits.shape[0], (len(rows), logits.shape)
    worst = total = kl_sum = 0.0
    count = flips = 0
    for t, row in enumerate(rows):
        at = mx.array([i for i, _ in row])
        ours = mx.array([v for _, v in row])
        theirs = logits[t][at]
        diff = mx.abs(ours - theirs)
        worst, total, count = max(worst, diff.max().item()), total + diff.sum().item(), count + len(row)
        p, q = mx.softmax(theirs), mx.softmax(ours)
        kl_sum += (p * (mx.log(p) - mx.log(q))).sum().item()
        best = mx.argmax(logits[t]).item()
        if best != row[0][0]:
            flips += 1
            print(f"  step {t}: ours {row[0][0]}, MLX {best}, whose lead there is {(logits[t][best] - logits[t][row[0][0]]).item():.4f}")
    print(f"{path}: {len(rows)} steps, logits off by {total / count:.5f} on average and {worst:.5f} at most, KL {kl_sum / len(rows):.2e}, {flips} other first choices")
