# qwen-mlx

A small, fast inference engine for **Qwen4-35B-A3B** on Apple Silicon, written from scratch in C++ and Metal. It is built to run a coding agent locally, with a context of 262,144 tokens.

- No Python and no dependencies beyond macOS. It reads the MLX-format weights directly but does not use the MLX library.
- OpenAI-compatible server with streaming, tool calls, reasoning and image input, plus a terminal chat.
- Prompts are processed by the GPU and the Neural Engine together, 1.3 to 1.6 times as fast as by the GPU alone.
- Conversations stay cached, so each turn only processes the tokens that are new.
- Speculative decoding from two sources: the model's own MTP head, and repetitions of the context, which make edits to existing code fast.
- The 12.8 GB n-gram table is streamed from SSD and never fully loaded.

It runs this one model, [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp), and finetunes of it in the same oQ4e quantisation, such as `mlx-community/Swift-Qwen4-35B-A3B-oQ4e-mtp`. The kernels are specialised for its shapes and quantisation.

## Requirements

- An Apple Silicon Mac with 36 GB of memory or more. With a full context the engine was measured at 27 GB, which leaves little for other apps on a 36 GB Mac. `--no-ane` turns the Neural Engine off, which was measured at 2 GB less. While it looks at a new image, the engine needs about 1.5 GB more.
- macOS 15 or later, and the Xcode command line tools.
- 33 GB of disk space for the model, preferably on the internal SSD.

Developed and tested only on an M4 Max (32-core GPU, 36 GB) with macOS 27.

## Install

```sh
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
    --local-dir ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
make install          # to ~/.local/bin; PREFIX=/usr/local make install for another place
qwen-mlx chat
```

The binary is self-contained, so you can delete the repository afterwards. To uninstall, run `make uninstall`, or `qwen-mlx service stop` and delete the binary.

## Use it with a coding agent

```sh
qwen-mlx launch opencode      # or qwen, or pi; arguments after the name go to the agent
```

This starts the server in the background if it is not running, and points the agent at it for this session. With `--model NAME` before the agent's name, the service changes to that model first. Your agent's own settings are not changed.

The service can also be controlled directly:

```sh
qwen-mlx service start            # also starts it after every login
qwen-mlx service status
qwen-mlx service stop             # also ends the start at login
```

It loads the model with the first request, which takes about 6 seconds, and frees that memory after 30 minutes without one. Conversations stay cached meanwhile, so the next message only waits for the model. `--idle MIN` changes the time, and `--idle 0` keeps the model loaded. The other server options work here too, for example `--ctx`.

The port is 8080. `--port N` changes it for `serve`, `service start` and `launch`; the service's port is remembered.

To run the server in a terminal instead, use `qwen-mlx serve`. For any other client, the API is at `http://localhost:8080/v1`; it accepts any model name and API key.

## Images

The coding agents above can pass images to the model, such as screenshots. In the terminal:

```sh
qwen-mlx gen "What is wrong in this dialog?" --image screenshot.png    # --image may be repeated
qwen-mlx chat                                                          # then: /image screenshot.png
```

API clients send them as `image_url` parts with a `data:` URL. The server does not download images from other addresses; the model is told that one was left out. PNG, JPEG, HEIC, WebP, GIF (its first frame) and whatever else macOS can read will do.

An image takes one token per 32x32 pixels. Larger ones are scaled down to 1.5 megapixels, which is about 1,500 tokens. The API's `detail` changes that limit: `low` is 0.26 megapixels (256 tokens), `high` 4.2 megapixels (4,096 tokens), which helps with small text.

## Choose a model

```sh
qwen-mlx models               # what is on this Mac and can run
qwen-mlx use swift            # make it the default; part of the name is enough
qwen-mlx chat --model swift   # only this time
```

Models are found in `~/Models`, in LM Studio's folder and in the Hugging Face cache. `--model` and `$QWEN_MLX_MODEL` also take a directory. A running service keeps its model until you start it again.

### What the server shows

In a terminal, `qwen-mlx serve` shows the request it is working on, one line for each finished one, and the averages while it waits. **PP** is the speed of reading the prompt, without the cached part but with the time for new images, and **GEN** the speed of writing the reply. The text of conversations is never shown. The service writes the same numbers to its log as plain lines. `NO_COLOR=1` turns the colours off.

### Server notes

- **There is no authentication.** The server only listens on localhost unless you pass `--host`.
- Requests are answered one at a time, in order. Waiting requests get keep-alive messages.
- A cancelled request keeps the part of the prompt it had already processed.
- `reasoning_effort` takes `xhigh`, `high` (default), `low` and `off`. Other common names are mapped to these.
- Not supported: audio and video, forced tool choice, JSON schema output, and the Anthropic and OpenAI Responses APIs.

## Performance

Measured on an M4 Max (32-core GPU, 36 GB).

| | |
|---|---|
| Generation, rewriting an existing file | 328 tok/s |
| Generation, new code | 181–201 tok/s |
| Generation, short chats | 106–127 tok/s |
| Generation, 256k tokens of context | 100–116 tok/s |
| Generation without speculative decoding | 80–87 tok/s |
| Prompt processing, 2k to 8k tokens | 1,360–1,750 tok/s |
| Prompt processing, 16k tokens | 1,775–1,810 tok/s |
| Prompt processing, 255,611 tokens | 1,442 tok/s (2 min 57 s) |
| Next turn after a 256k-token prompt | first token in 0.35 s |
| Looking at a new image of 256 / 616 / 1,508 / 2,040 tokens | 0.2 / 0.4 / 1.3 / 2.1 s |

The time for an image comes on top of processing its tokens like any others. It is only needed once: later turns of the conversation find the image in the cache.

Generation speed depends on how predictable the text is. `--draft` limits how many tokens the MTP head proposes per pass.

### The Neural Engine

It takes over most of the dense matrices while the GPU does attention and the experts. Generation does not use it. With `--no-ane`, the same prompts run at 1,110–1,270 tok/s (2k to 8k tokens) and 972 tok/s (255,611 tokens).

- It is ready a few seconds after the model, or later the first time a model is used, because macOS has to compile its programs. Until then the GPU works alone.
- macOS keeps the compiled programs, about 3 GB per model, in a system cache that it manages itself.
- Prompts of fewer than 384 new tokens do not use it, because they would not get faster.
- It rounds a little more coarsely than the GPU, see below.

Prompt processing slows down after some 10 seconds of continuous work, probably because the Mac lowers its GPU clock. The long prompt in the table includes that.

## Accuracy

Checked against the MLX implementation at full precision (fp32), on 648 positions over eight prompts of 5 to 30,000 tokens:

| | Same top token | Mean logit difference, range over prompts |
|---|---|---|
| qwen-mlx | 637 / 648 | 0.20–0.30 |
| MLX, bf16 | 627 / 648 | 0.28–0.41 |

This table is for the GPU alone. With the Neural Engine, prompts come out between the two. On another 8,192 positions of one text, also against fp32:

| | Same top token | KL divergence |
|---|---|---|
| qwen-mlx, `--no-ane` | 98.1% | 0.0033 |
| qwen-mlx | 97.6% | 0.0048 |
| MLX, bf16 | 97.0% | 0.0080 |

The comparison stops at 30,000 tokens. Beyond that, the check was a retrieval test: in a 255,611-token prompt, three facts hidden at 10%, 50% and 95% were all found.

For images, the vision tower was compared on four pictures of 152 to 2,040 tokens. Its output is within 0.05% to 0.14% of fp32, where MLX at bf16 is 4% to 7% away. The replies to two pictures, 335 positions, against fp32:

| | Same top token | KL divergence, over the 20 likeliest tokens |
|---|---|---|
| qwen-mlx, `--no-ane` | 324 / 335 | 0.010 |
| MLX, bf16 | 320 / 335 | 0.033 |

The KV cache is stored in 8 bits, which costs a little accuracy and keeps a full context at about 3.3 GB.

## Development

```sh
make test           # unit tests, no model needed
make model-tests    # tests against the model, see tests/model/README.md
```

[docs/architecture.md](docs/architecture.md) describes the structure of the code and the main design decisions. `qwen-mlx prof` shows the GPU time per kernel.
