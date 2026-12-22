# Tests that need the model

Stop any running server first; two copies of the model do not fit in 36 GB.

```sh
make model-tests
build/tests/sessions ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp     # conversation cache against uncached runs
build/tests/passes ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp       # passes of 2 to 8 tokens against single tokens
build/tests/together ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp     # passes that several sequences share against single tokens
build/tests/offload ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp      # prefill with the Neural Engine against the GPU alone
build/tests/vision ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp picture.png out   # the vision tower alone

./metalinfer serve 8080 &
python3 tests/model/server_test.py 8080                                # the API, end to end
```

`sessions`, `passes` and `together` also take the directory of Muse Glimmer. Its logits are compared with MLX at fp32 in a Python that has mlx-vlm:

```sh
./metalinfer force ids.txt out.txt 8 --model glimmer
python3 tests/model/glimmer_reference.py ~/Models/mlx-community/Muse-Glimmer-1.5-30B-oQ4e ids.txt out.txt
```

`build/tests/vision` also writes the pixels and embeddings of the picture. `vision_reference.py` compares them with MLX, in a Python that has mlx-vlm and transformers:

```sh
python3 tests/model/vision_reference.py ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp picture.png out
```

The same for Muse Glimmer, which the test finds by the model's directory:

```sh
build/tests/vision ~/Models/mlx-community/Muse-Glimmer-1.5-30B-oQ4e picture.png out
python3 tests/model/glimmer_vision_reference.py ~/Models/mlx-community/Muse-Glimmer-1.5-30B-oQ4e picture.png out
```

The draft model can be compared without the large one, in a Python that has dflash-mlx. The difference to fp32 is mostly the rounding of its matrices:

```sh
build/tests/draft ~/Models/RadixArk/Qwen4-35B-A3B-Dflash2 out
python3 tests/model/draft_reference.py ~/Models/RadixArk/Qwen4-35B-A3B-Dflash2 out
```

After changing a kernel, compare the logits with a build from before the change. The files are identical unless the arithmetic changed:

```sh
./metalinfer force ids.txt before.txt    # ids.txt: prompt token ids, then a line of ids to continue with, comma-separated
```
