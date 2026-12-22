# metalinfer

A small, fast inference engine for large language models on Apple Silicon, written from scratch in C++ and Metal. It is built to run a coding agent locally, with a context of 262,144 tokens, and has kernels of its own for each family of models:

| | Model | Format |
|---|---|---|
| **Qwen4-35B-A3B** | [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) and finetunes in the same quantisation, such as `mlx-community/Swift-Qwen4-35B-A3B-oQ4e-mtp` | oQ4e |
| **Muse Glimmer 1.5 30B** | `mlx-community/Muse-Glimmer-1.5-30B-oQ4e` | 4 to 6 bits per matrix, in groups of 64 |

- No Python and no dependencies beyond macOS. It reads the MLX-format weights directly but does not use the MLX library.
- OpenAI-compatible server with streaming, tool calls and reasoning, plus a terminal chat. Both models take images.
- Prompts for Qwen4 are processed by the GPU and the Neural Engine together, 1.3 to 1.6 times as fast as by the GPU alone.
- Conversations stay cached, so each turn only processes the tokens that are new.
- Speculative decoding from two sources: a draft head or draft model, and repetitions of the context, which make edits to existing code fast. Drafts never change what the model would have said.
- Qwen4's 12.8 GB n-gram table is streamed from SSD and never fully loaded.

The kernels are specialised for the shapes of these models, so other sizes of the same families do not run.

## Requirements

- An Apple Silicon Mac with 36 GB of memory or more. With Qwen4 and a full context the engine was measured at 27 GB, which leaves little for other apps on a 36 GB Mac. `--no-ane` turns the Neural Engine off, which was measured at 2 GB less. While it looks at a new image the engine needs more: about 1.5 GB for Qwen4, and about 4 GB for Muse Glimmer, whose vision tower has weights of 3.8 GB.
- macOS 15 or later, and the Xcode command line tools.
- Disk space for the model, preferably on the internal SSD: 33 GB for Qwen4, 22 GB for Muse Glimmer with its draft model.

Developed and tested only on an M4 Max (32-core GPU, 36 GB) with macOS 27.

## Install

```sh
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
    --local-dir ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
make install          # to ~/.local/bin; PREFIX=/usr/local make install for another place
metalinfer chat
```

A second, small model drafts tokens for the large one, which makes generation faster. For Qwen4 it is optional, 0.8 GB:

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/Models/RadixArk/Qwen4-35B-A3B-Dflash2
```

Muse Glimmer needs one to generate fast, with 4 bits in MLX format:

```sh
hf download mlx-community/Muse-Glimmer-1.5-30B-oQ4e --local-dir ~/Models/mlx-community/Muse-Glimmer-1.5-30B-oQ4e
hf download kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit --local-dir ~/Models/kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit
metalinfer chat --model glimmer
```

The draft model is found by itself, wherever models are looked for; `metalinfer models` shows it, and `--draft-model DIR` names another one. Without it everything works, only slower. The one for Qwen4 also fits its finetunes.

The binary is self-contained, so you can delete the repository afterwards. To uninstall, run `make uninstall`, or `metalinfer service stop` and delete the binary.

## Use it with a coding agent

```sh
metalinfer serve                # in one terminal, or `metalinfer service start` for the background
metalinfer launch opencode      # in another; or qwen, or pi; arguments after the name go to the agent
```

`launch` points the agent at the server that is running, for this session, under the name of its model. It does not start a server. Your agent's own settings are not changed.

The server can also run in the background:

```sh
metalinfer service start            # also starts it after every login
metalinfer service status
metalinfer service stop             # also ends the start at login
```

It loads the model with the first request, which takes about 6 seconds, and frees that memory after 30 minutes without one. Conversations stay cached meanwhile, so the next message only waits for the model. `--idle MIN` changes the time, and `--idle 0` keeps the model loaded. The other server options work here too, for example `--ctx`.

The port is 8080. `--port N` changes it for `serve`, `service start` and `launch`; the service's port is remembered.

For any other client, the API is at `http://localhost:8080/v1`; it accepts any model name and API key.

## Images

Both models look at pictures. The coding agents above can pass images to the model, such as screenshots. In the terminal:

```sh
metalinfer gen "What is wrong in this dialog?" --image screenshot.png    # --image may be repeated
metalinfer chat                                                          # then: /image screenshot.png
```

API clients send them as `image_url` parts with a `data:` URL. The server does not download images from other addresses; the model is told that one was left out. PNG, JPEG, HEIC, WebP, GIF (its first frame) and whatever else macOS can read will do.

A picture becomes a grid of tokens, and each token covers a square of pixels: 32x32 for Qwen4, 28x28 for Muse Glimmer. Each model resizes the picture the way its own image processor does, with bicubic for Qwen4 and Lanczos for Muse Glimmer. Larger ones are scaled down to 1.5 megapixels, which is about 1,500 tokens for Qwen4 and about 2,000 for Muse Glimmer. The API's `detail` changes that limit: `low` is 0.26 megapixels, at most 256 tokens for Qwen4 and 334 for Muse Glimmer, and `high` 4.2 megapixels, 4,096 tokens for both, which helps with small text.

## Choose a model

```sh
metalinfer models               # what is on this Mac and can run
metalinfer use swift            # make it the default; part of the name is enough
metalinfer chat --model swift   # only this time
```

Models are found in `~/Models`, in LM Studio's folder and in the Hugging Face cache. `--model` and `$METALINFER_MODEL` also take a directory. A running service keeps its model until you start it again.

The engine was once called `qwen-mlx`. It still reads the settings saved under that name, and `metalinfer service start` replaces a service registered under it.

### What the server shows

In a terminal, `metalinfer serve` shows the request that has the model, how many others wait for it, one line for each finished one, and the averages while it waits. **PP** is the speed of reading the prompt, without the cached part but with the time for new images, and **GEN** the speed of writing the reply, both without the time in which only other requests were served. The text of conversations is never shown. The service writes the same numbers to its log as plain lines. `NO_COLOR=1` turns the colours off.

### Server notes

- **There is no authentication.** The server only listens on localhost unless you pass `--host`.
- Up to 4 requests are answered at the same time, such as those of several agents. Those that write their replies share the passes of the model, which is faster than one after the other. Prompts are read in turns: the request that had the model for the shortest time goes next, so a short question does not wait for a long prompt. Requests that begin alike wait until the first one has read that part. Each further request at the same time takes up to 0.4 GB, which is kept. Waiting requests get keep-alive messages.
- A cancelled request keeps the part of the prompt it had already processed.
- `reasoning_effort` takes `xhigh`, `high` (default), `medium`, `low` and `off`. Other common names are mapped to these, and `medium` is the same as `high` for Qwen4. Muse Glimmer may still think a little when it is `off` and there are tools.
- Temperature, top-k and top-p come from the model's `generation_config.json` unless the request or the command line sets them.
- Not supported: audio and video, forced tool choice, JSON schema output, and the Anthropic and OpenAI Responses APIs.

## Performance

Measured on an M4 Max (32-core GPU, 36 GB).

### Qwen4-35B-A3B

Generation through the server, 300 tokens each, one greedy and two sampled runs:

| | With the draft model | Without it |
|---|---|---|
| Rewriting an existing file | 353–361 tok/s | 357–365 tok/s |
| New code | 239–267 tok/s | 191–209 tok/s |
| Reviewing code | 146–158 tok/s | 133–169 tok/s |
| Reasoning about code | 133–149 tok/s | 113–143 tok/s |
| Short chats | 128–158 tok/s | 128–160 tok/s |

The rest was measured without the draft model:

| | |
|---|---|
| Generation, 256k tokens of context | 100–116 tok/s |
| Generation without speculative decoding | 80–87 tok/s |
| Prompt processing, 2k to 8k tokens | 1,360–1,750 tok/s |
| Prompt processing, 16k tokens | 1,775–1,810 tok/s |
| Prompt processing, 255,611 tokens | 1,442 tok/s (2 min 57 s) |
| Next turn after a 256k-token prompt | first token in 0.35 s |
| Looking at a new image of 256 / 616 / 1,508 / 2,040 tokens | 0.2 / 0.4 / 1.3 / 2.1 s |

With the draft model, prompts of 2,700 to 22,700 tokens are read about 4 to 5% faster, and the server took 24 instead of 26 GB.

The time for an image comes on top of processing its tokens like any others. It is only needed once: later turns of the conversation find the image in the cache.

Generation speed depends on how predictable the text is. `--draft` limits how many tokens are proposed per pass.

### Muse Glimmer 1.5 30B

With the draft model, greedy, in two runs through the server:

| | |
|---|---|
| Generation, rewriting an existing file | 94–126 tok/s |
| Generation, new code | 61–88 tok/s |
| Generation, short chats | 36–46 tok/s |
| Generation without speculative decoding | 20 tok/s |
| Prompt processing, 2k to 8k tokens | 162–184 tok/s |

Every token needs the whole model, where Qwen4 only needs a few of its experts. That makes long prompts slow: 7,460 tokens take 41 to 45 seconds. The cache matters all the more.

### The Neural Engine

Qwen4 uses it for prompts. It takes over most of the dense matrices while the GPU does attention and the experts. Generation does not use it. With `--no-ane`, the same prompts run at 1,110–1,270 tok/s (2k to 8k tokens) and 972 tok/s (255,611 tokens).

- It is ready a few seconds after the model, or later the first time a model is used, because macOS has to compile its programs. Until then the GPU works alone.
- macOS keeps the compiled programs, about 3 GB per model, in a system cache that it manages itself.
- Prompts of fewer than 384 new tokens do not use it, because they would not get faster.
- It rounds a little more coarsely than the GPU, see below.

Prompt processing slows down after some 10 seconds of continuous work, probably because the Mac lowers its GPU clock. The long prompt in the table includes that.

## Accuracy

### Qwen4-35B-A3B

Checked against the MLX implementation at full precision (fp32), on 648 positions over eight prompts of 5 to 30,000 tokens:

| | Same top token | Mean logit difference, range over prompts |
|---|---|---|
| metalinfer | 637 / 648 | 0.20–0.30 |
| MLX, bf16 | 627 / 648 | 0.28–0.41 |

This table is for the GPU alone. With the Neural Engine, prompts come out between the two. On another 8,192 positions of one text, also against fp32:

| | Same top token | KL divergence |
|---|---|---|
| metalinfer, `--no-ane` | 98.1% | 0.0033 |
| metalinfer | 97.6% | 0.0048 |
| MLX, bf16 | 97.0% | 0.0080 |

The comparison stops at 30,000 tokens. Beyond that, the check was a retrieval test: in a 255,611-token prompt, three facts hidden at 10%, 50% and 95% were all found.

For images, the vision tower was compared on four pictures of 152 to 2,040 tokens. Its output is within 0.05% to 0.14% of fp32, where MLX at bf16 is 4% to 7% away. The replies to two pictures, 335 positions, against fp32:

| | Same top token | KL divergence, over the 20 likeliest tokens |
|---|---|---|
| metalinfer, `--no-ane` | 324 / 335 | 0.010 |
| MLX, bf16 | 320 / 335 | 0.033 |

The KV cache is stored in 8 bits, which costs a little accuracy and keeps a full context at about 3.3 GB.

### Muse Glimmer 1.5 30B

Against MLX at fp32, on 258 positions after prompts of 4 and 3,301 tokens: 257 have the same top token, and the two candidates of the other one are 0.0014 apart. The logits are off by 0.005 and 0.008 on average, and the KL divergence is below 0.00002. The KV cache is stored in fp16.

## Development

```sh
make test           # unit tests, no model needed
make model-tests    # tests against the model, see tests/model/README.md
```

[docs/architecture.md](docs/architecture.md) describes the structure of the code and the main design decisions. [docs/performance.md](docs/performance.md) has the limits of the hardware and what was tried to get closer to them. `metalinfer prof` shows the GPU time per kernel.
