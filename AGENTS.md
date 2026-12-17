# AGENTS.md

Inference engine for one model, Qwen4-35B-A3B in oQ4e quantisation, on Apple Silicon. C++20, Objective-C++ and Metal, with no dependencies beyond macOS. Despite the name it does not use MLX, only the MLX weight format.

Read [docs/architecture.md](docs/architecture.md) before changing `src/model`, `src/gpu`, `src/engine` or `kernels`. [README.md](README.md) has the user-facing behaviour and the published measurements.

## Commands

```sh
make -j8            # ./qwen-mlx; a full build takes about 10 seconds
make test           # unit tests: no model, no GPU; run after every change
make model-tests    # only builds them; how to run them: tests/model/README.md
xcrun metal -std=metal3.2 -fsyntax-only build/kernels.metal    # check kernels, after make
```

- `make` does not compile the kernels. They are embedded as source and compiled when a command loads the model, so a typo in a kernel passes the build. The last command finds it in a second, if the Metal toolchain is installed.
- The build has no warnings under `-Wall -Wextra`. Keep it that way.
- Check that the build succeeded before you trust a test or a benchmark: after a failed one, the old binary is still there.

## Running the model

- The weights take 20 GB, and two copies do not fit in 36 GB. Before anything that loads the model, look for a running one with `./qwen-mlx service status` and `pgrep -x qwen-mlx`. Ask before stopping one that you did not start.
- Stop test servers with SIGTERM. Background jobs of scripts ignore SIGINT, and a server left behind answers the next test from its cache.
- Run long tests under `caffeinate -is`.

## Layout

`main.cpp` → `cli` → `server` → `engine` → `model` → `text`, `gpu` → `image` → `base`. A folder only includes from the ones after it, and `text` and `gpu` do not include each other. `text` and the protocol code in `server` stay free of GPU code, so that the unit tests can run without a model.

- The Makefile finds sources by wildcard, one folder deep: `src/*/*.cpp`, `src/*/*.mm`, `tests/unit/*.cpp`, `tests/model/*.mm`.
- A new kernel file has to be added to `KERNELS` in the Makefile. `common.metal` comes first, because all of them are compiled as one unit.
- Kernels are looked up by name in `Model::loadPipelines` (`src/model/load.mm`), often with a suffix: `_one` for passes of 1 token, `_multi` for 2 to 8, `_rest` for the small tiles of a prefill matrix. A search for the full name may find nothing although the kernel is used.
- Shapes are constants in `kernels/common.metal`, and `Model::load` checks the model against the same numbers. The loader rearranges the weights for the kernels, so a change of layout needs both sides.
- Each unit test is a program of its own: `EXPECT_EQ` and `EXPECT_THROWS` from `tests/expect.h`, and `return finish("name")` at the end.

## Rules that are easy to break

- **The GPU must never wait for the Neural Engine.** macOS aborts a command buffer that waits for an event for more than 5 seconds, and then ignores the whole queue. Use `Cmd::splitHeld` and `AneQueue::commitAfter`.
- `MTLResidencySet` is not thread-safe. Hold `Metal::residentLock` for every use.
- fp16 overflows at 256 squared, and the first token of a prompt reaches about 170. Scale values down before squaring them on the Neural Engine.
- Rows and columns that only fill up a tile hold leftovers of an earlier pass. A weight of zero does not remove a NaN, so write zeros over them where they enter a sum.
- All images are the same token. What compares or cuts a history has to look at `Sequence::pictures` too.
- Use `AneProgram::silu`, not the built-in one of Core ML, which is off by up to 0.015.
- Drafts may only change the speed. Emitted tokens always come from the model's own logits.
- The server has no authentication, so it listens on localhost unless `--host` says otherwise.

## Checking a change

**Arithmetic.** Save the output of `./qwen-mlx force ids.txt before.txt` with the old build, repeat it with the new one, and compare with `cmp`. With `--image FILE`, `ids.txt` holds the placeholders. The output is the same on every run, so a refactor has to give identical files. `force`, `logits`, `check`, `bench`, `benchgen` and `prof` only use the GPU. `build/tests/offload` covers the Neural Engine, `build/tests/vision` the vision tower.

**Accuracy.** The reference is MLX at fp32, not its default bf16, which flips nearly tied tokens itself. Compare the top-20 logits or the KL divergence, not the generated text: greedy text may differ between draft depths, cache states, and with or without the Neural Engine. That is rounding, not a bug.

**Speed.** `bench` times passes, `benchgen` generations and `prof` single kernels. `gen` and `serve` print prompt speed, including the Neural Engine once it has loaded.

- Alternate the old and the new binary. Never compare with numbers from another session.
- Only compare prompts of the same length: after about 10 seconds of prefill the GPU slows down by a quarter.
- Log `pmset -g batt` with the results. On battery the Mac may run in another power mode.

**Failures.** Test or review what happens when a program fails, a request is cancelled or the Mac sleeps. Serious bugs there have passed every accuracy, API and long-context test.

## Limits and rejected ideas

Measured on an M4 Max (32-core GPU, 36 GB). Try a rejected idea again only with a new reason. The GPU reads at most about 378 GB/s from main memory (shared and private buffers alike, measured on a 2 GB stream), so the 2.9 GB a pass reads need at least 7.8 ms.

- **Generation** is bound by memory bandwidth: 7.8 ms per 1-token pass at best, about 11 ms now. The kernels already reach that rate when dispatches overlap (removing the barriers as a timing-only diagnostic gives about 8.4 ms, 352 GB/s); the rest is the drain of 13 to 14 dependent dispatch groups per layer. Capturing it needs a persistent kernel with a device-wide barrier. The lever in the current design is more correct drafts per pass, not faster passes.
- **Prefill** is bound by compute: 1,400 to 1,500 tok/s is realistic for the GPU alone, and about 1,800 is reached with the Neural Engine.

| Rejected | Because |
|---|---|
| Ending drafts early on a small logit margin; draft depth 3 | slower |
| Draft vocabulary below 131,072 | fewer drafts accepted in new code |
| A fixed sleep before polling the GPU | halves the throughput |
| Expert kernels with more than 2x4 tiles per simdgroup | registers spill, 2 to 4 times slower |
| Sharing the experts' inputs through threadgroup memory | tried for speed and dropped; no numbers kept |
| int8 weights on the Neural Engine, one scale per row | double the KL divergence, 50 to 80 s to load |
| int8 weights on the Neural Engine, one scale per 64 values | no longer runs on the Neural Engine |
| Only the projections on the Neural Engine | 1,404 instead of 1,555 tok/s at 61k tokens |
| The first hyper-connection on the Neural Engine too | less accurate, hardly faster |
| Vision attention with 1, 3 or 4 tiles of 8 patches per simdgroup instead of 2 | 1.13, 0.90 and 0.71 instead of 0.68 s for 1,508 tokens |
| Keys of the vision attention stored transposed | no difference |
| Persistent grid with a contiguous row range per simdgroup | gained 5% on `proj` and 1.7% on `gdn_proj` but starved the wide kernels of simdgroups; net slower in `bench` |

## Style

- Match the code around you: 4 spaces, lines up to about 120 characters, `camelCase` functions, `kName` constants, `#pragma once`.
- `///` documents a declaration; `//` explains why, not what. Plain, short sentences, British spelling.
- Report errors with `check(ok, message)` and `die(message)` from `base/common.h`. The message is shown to the user.
- No new dependencies, and no Python outside `tests/`.
- Update `README.md` and `docs/architecture.md` when a change makes them wrong. Only publish numbers that you measured.

## Git

- Commit or push only when asked to, directly on `main`, and only what is staged.
- No co-author or "generated with" lines in commit messages.
- The project and the command are called `qwen-mlx`.
