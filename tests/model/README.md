# Tests that need the model

Stop any running server first; two copies of the model do not fit in 36 GB.

```sh
make model-tests
build/tests/sessions ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp     # conversation cache against uncached runs
build/tests/passes ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp       # passes of 2 to 8 tokens against single tokens
build/tests/offload ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp      # prefill with the Neural Engine against the GPU alone
build/tests/vision ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp picture.png out   # the vision tower alone

./qwen-mlx serve 8080 &
python3 tests/model/server_test.py 8080                                # the API, end to end
```

`build/tests/vision` also writes the pixels and embeddings of the picture. `vision_reference.py` compares them with MLX, in a Python that has mlx-vlm and transformers:

```sh
python3 tests/model/vision_reference.py ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp picture.png out
```

After changing a kernel, compare the logits with a build from before the change. The files are identical unless the arithmetic changed:

```sh
./qwen-mlx force ids.txt before.txt    # ids.txt: prompt token ids, then a line of ids to continue with, comma-separated
```
