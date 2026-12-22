# AGENTS.md

Inference engine for two families of models on Apple Silicon: Qwen4-35B-A3B in oQ4e quantisation, and Muse Glimmer 1.5 30B in 4 to 6 bits. C++20, Objective-C++ and Metal, with no dependencies beyond macOS. It reads the MLX weight format but does not use MLX.

Read [docs/architecture.md](docs/architecture.md) before changing `src/qwen4`, `src/glimmer`, `src/model`, `src/gpu`, `src/engine` or `kernels`. [README.md](README.md) has the user-facing behaviour and the published measurements.

## Commands

```sh
make -j8            # ./metalinfer
make test           # unit tests: no model, no GPU; run after every change
make model-tests    # only builds them; how to run them: tests/model/README.md
xcrun metal -std=metal3.2 -fsyntax-only build/kernels.metal    # check kernels, after make
```

- `make` does not compile the kernels. They are embedded as source and compiled when a command loads the model, so a typo in a kernel passes the build. The last command finds it, if the Metal toolchain is installed.
- The build has no warnings under `-Wall -Wextra`. Keep it that way.
- Check that the build succeeded before you trust a test or a benchmark: after a failed one, the old binary is still there.

## Running the model

- Two models do not fit in memory. Before anything that loads the model, look for a running one with `./metalinfer service status` and `pgrep -x metalinfer`. Ask before stopping one that you did not start.
- Stop test servers with SIGTERM. Background jobs of scripts ignore SIGINT, and a server left behind answers the next test from its cache.
- Run long tests under `caffeinate -is`.

## Layout

`main.cpp` → `cli` → `server` → `engine` → `model` → `text`, `gpu` → `image` → `base`. A folder only includes from the ones after it, and `text` and `gpu` do not include each other. `qwen4` and `glimmer` implement the interface in `model/model.h`; only `loadModel` in `src/cli/session.mm` includes them, and they do not include each other. How to add a family is in docs/architecture.md. `text` and the protocol code in `server` stay free of GPU code, so that the unit tests can run without a model.

- The Makefile finds sources by wildcard, one folder deep: `src/*/*.cpp`, `src/*/*.mm`, `tests/unit/*.cpp`, `tests/unit/*.mm`, `tests/model/*.mm`.
- A new kernel file has to be added to `KERNELS` in the Makefile. `common.metal` comes first, because all of them are compiled as one unit.
- Kernels are looked up by name in `loadPipelines` (`load.mm` of each family) and in `src/model/dense_ops.mm` and `dflash.mm`, often with a suffix. For Qwen4: `_one` for passes of 1 token, `_multi` for 2 to 8, `_rest` for the small tiles of a prefill matrix. A search for the full name may find nothing although the kernel is used.
- Shapes are constants in `kernels/common.metal` and `kernels/glimmer.metal`, and `load` checks the model against the same numbers. The loader rearranges the weights for the kernels, so a change of layout needs both sides.
- Each unit test is a program of its own: `EXPECT_EQ` and `EXPECT_THROWS` from `tests/expect.h`, and `return finish("name")` at the end.

## Rules that are easy to break

- **The GPU must never wait for the Neural Engine.** macOS aborts a command buffer that waits for an event for more than 5 seconds, and then ignores the whole queue. Use `Cmd::splitHeld` and `AneQueue::commitAfter`.
- `MTLResidencySet` is not thread-safe. Hold `Metal::residentLock` for every use.
- fp16 overflows at 256 squared, and the first token of a prompt comes close to that. Scale values down before squaring them on the Neural Engine.
- Rows and columns that only fill up a tile hold leftovers of an earlier pass. A weight of zero does not remove a NaN, so write zeros over them where they enter a sum.
- `kernels/dense.metal` sums 64 products in fp16, so its inputs are scaled (`kIn`, `kAct`), and every buffer of inputs needs its sums per 64 columns: write both with `put_input`.
- Only the thread that has the turn (`TurnQueue`) may use the model or the `SessionCache`. Whatever belongs to one sequence goes into the lane (`Live`), not into the model or `Scratch`.
- All images are the same token. What compares or cuts a history has to look at `Sequence::pictures` too.
- Use `AneProgram::silu`, not the built-in one of Core ML, which is inaccurate.
- Drafts may only change the speed. Emitted tokens always come from the model's own logits. Random choices go through `Dice`, whose noise depends only on seed, place and token.
- The server has no authentication, so it listens on localhost unless `--host` says otherwise.

## Checking a change

**Arithmetic.** Save the output of `./metalinfer force ids.txt before.txt` with the old build, repeat it with the new one, and compare with `cmp`. With `--image FILE`, `ids.txt` holds the placeholders. The output is the same on every run, so a refactor has to give identical files. `force`, `logits`, `check`, `bench`, `benchgen` and `prof` only use the GPU. `build/tests/draft` covers the draft models, `build/tests/offload` the Neural Engine, `build/tests/vision` the vision tower.

**Accuracy.** The reference is MLX at fp32, not its default bf16, which flips nearly tied tokens itself. Compare the top-20 logits or the KL divergence, not the generated text: greedy text may differ between draft depths, cache states, and with or without the Neural Engine. That is rounding, not a bug.

For Muse Glimmer, `tests/model/glimmer_reference.py` compares the output of `force` with MLX.

**Speed.** `bench` times passes, `benchgen` generations and `prof` single kernels. `gen` and `serve` print prompt speed, including the Neural Engine once it has loaded.

- Alternate the old and the new binary. Never compare with numbers from another session.
- Only compare prompts of the same length: the GPU slows down during a long prefill.
- Log `pmset -g batt` with the results. On battery the Mac may run in another power mode.

**Failures.** Test or review what happens when a program fails, a request is cancelled or the Mac sleeps. Serious bugs there have passed every accuracy, API and long-context test.

## Making it faster

Read [docs/performance.md](docs/performance.md) first. It has the measured limits of the machine and the ideas that were tried and rejected.

- Generation is bound by memory bandwidth, so look for more correct drafts per pass, not for faster passes. Prefill is bound by compute.
- Try a rejected idea again only with a new reason.
- Add what you measure or reject to that file, with the numbers. Do not put measurements in this one.

## Style

- Match the code around you: 4 spaces, lines up to about 120 characters, `camelCase` functions, `kName` constants, `#pragma once`.
- `///` documents a declaration; `//` explains why, not what. Plain, short sentences, British spelling.
- Report errors with `check(ok, message)` and `die(message)` from `base/common.h`. The message is shown to the user.
- No new dependencies, and no Python outside `tests/`.
- Update `README.md` and `docs/architecture.md` when a change makes them wrong. Only publish numbers that you measured.

## Git

- Commit or push only when asked to, directly on `main`, and only what is staged.
- No co-author or "generated with" lines in commit messages.
- The project and the command are called `metalinfer`.
