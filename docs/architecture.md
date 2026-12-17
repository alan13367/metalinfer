# Architecture

## Layers

Each layer only depends on the ones below it.

```
main.cpp             picks the command
cli/                 options, terminal chat, serve, background service, agent launcher, developer tools
server/              HTTP, the OpenAI protocol, request queue
engine/              conversation cache, sampling, speculative decoding loop
model/               the network: weights, state, passes
text/       gpu/     tokenizer, prompt format, reply parser  |  Metal and Neural Engine wrappers
image/               reads image files and resizes them
base/                errors, files, JSON, base64, SIMD helpers
```

`text/` knows nothing about the GPU, and neither does the protocol code in `server/`. That is what lets the unit tests run without a model.

| Folder | Files |
|---|---|
| `model/` | `load` reads the checkpoint · `state` buffers and snapshots · `inputs` embeddings and n-gram rows · `prefill` chunks of up to 4096 tokens · `offload` the part of prefill that runs on the Neural Engine · `step` passes of 1 to 8 tokens · `draft` the MTP head · `sequence` the KV cache of one conversation · `vision` the vision tower · `profile` time per kernel |
| `engine/` | `session_cache` reuse between requests · `generate` the generation loop · `drafter` chooses the tokens to check · `repeat_finder` · `sampler` |
| `cli/` | `models` finds and names models · `settings` the default model and port · `service` the launchd agent · `launch` runs a coding agent on the server |
| `server/` | `http` transport · `chat_request` and `chat_reply` the two directions of the protocol · `server` puts them together · `console` what the terminal shows · `turn_queue`, `stop_filter` |
| `kernels/` | one file per building block, each with its step kernels first and its prefill kernels after. They are joined in the order the Makefile lists, embedded in the binary and compiled at startup. |

## Two paths through the model

**Prefill** handles up to 4096 tokens per pass with matrix kernels, or 2048 on the GPU alone. One chunk runs, the next is queued behind it, and a thread reads the n-gram rows of the one after. Compute is the limit here, so the Neural Engine helps; the next section describes how.

**Step** handles 1 to 8 tokens per pass with kernels that read the weights as one contiguous stream, because memory bandwidth is the limit there. The dense matrices use the GPU's matrix units, which work on 8 tokens at once, so for them 8 tokens cost about as much as 1. The experts are different: each token picks its own, so a pass reads more of them the wider it is. One pass takes about 11 ms for 1 token, 17 ms for 4 and 21 ms for 8.

On an M4 Max the GPU reads at most about 378 GB/s from main memory (shared and private buffers alike, measured on a 2 GB stream), so the 2.94 GB one pass reads need at least 7.8 ms. The kernels reach that rate when dispatches are allowed to overlap: with the barriers removed a 1-token pass runs in about 8.4 ms. The remaining 2.7 ms is the drain of 13 to 14 dependent dispatch groups per layer. Removing it would need a persistent kernel with a device-wide barrier, which the step path does not use.

That makes long drafts worthwhile when they are likely to be right. `Drafter` takes them from two sources: the MTP head, which costs about 1 ms per token, and an earlier place in the context that continues the last few tokens, which is free. It learns during a generation how often each is right, and extends a draft as long as that should raise the tokens per second. One pass checks the draft together with the token before. Emitted tokens always come from the model's own logits, so drafts change the speed and not the choice. The next pass is encoded while the current one runs.

Every pass starts with the n-gram rows of its tokens, 16 per token, which the CPU copies from the file: about 0.2 ms per token, while the GPU has nothing to do. `Model::draft` hides most of it. The GPU signals each draft as soon as it is picked, and the CPU reads that token's rows while the GPU works on the next one.

## Prefill on two processors

The Neural Engine multiplies large fp16 matrices faster than the GPU does (about 14 against 9 TFLOPS for the projections), and running both at once hardly slows either. It only takes networks of fixed shape, so it gets the dense matrices, in two programs per layer:

| | Runs on |
|---|---|
| first hyper-connection | GPU |
| projections before attention | Neural Engine, `proj` |
| attention or linear attention | GPU |
| output projection, residual streams, second hyper-connection, router scores, shared expert | Neural Engine, `after` |
| choice of experts, experts | GPU |

A layer alternates between the two, so one of them would always wait. A chunk is therefore cut into 2 to 4 parts that are in different stages. `Offload::plan` simulates both processors with typical stage times and returns the order of the stages for the GPU. The parts pass through attention in order, because each one continues the state of the one before.

- **Programs** are built by `AneProgram` (`gpu/ane`) as Core ML networks in memory. They process 256 tokens at a time, the fastest size for these matrices. Matrices with more than 2048 columns are cut into pieces, which is nearly twice as fast.
- **Memory** is shared without copying, but the layout is transposed, so `kernels/ane.metal` converts on the way in and out.
- **Order** is kept by `AneQueue`. The GPU sets an event when the input of a job is ready. The command buffers that need the job's output already have their place in the GPU's queue, but are only committed once the job has ended. The GPU never waits for the Neural Engine itself: macOS aborts command buffers that wait for more than 5 seconds, for example because the Mac went to sleep, and then refuses everything else on that queue.
- **Loading** happens in the background. Prefill checks before every chunk whether the programs are ready, and uses the GPU alone if they are not, if they failed to load, if the chunk has fewer than 384 tokens, or if the Mac has less than 36 GB.
- **Failures** of a program end the request with an error, because the state is garbage then. The programs are freed, and later prompts use the GPU alone until the model is loaded again.

Three choices were made for accuracy. The weights are fp16, because 8 bits per value with one scale per row doubled the error. And `silu` is computed as x · sigmoid(x), because the built-in function is off by up to 0.015. Values are divided by 4 before they are squared for the RMS norm: the first token of a prompt reaches about 170, and fp16 overflows at 256 squared.

## Images

An image becomes a grid of tokens of 32x32 pixels. In the prompt they are placeholders, all the same token. `renderPrompt` puts in as many as the image needs and notes where they are (`ImageSpan`). It knows that from the size in the file's header.

`Vision::look` turns the pixels into one embedding per token: 27 transformer blocks over patches of 16x16 pixels, then a merger that joins 2x2 of them. It runs on the GPU before the prefill, in fp32 except for the queries, keys and values, and borrows its buffers. Its weights, 0.9 GB, are read when a prompt brings a new image, which takes less than 0.1 s from the page cache, and are freed after it. Up to 128 MB of embeddings are kept, in case a conversation has to be read again. In prefill, `pf_image` writes them over those of the placeholders.

Every patch attends to every other, so the time grows faster than the number of pixels. That, and not the memory, is the reason for the limit of 1.5 megapixels.

**Positions** are three numbers per token: time, row and column. They are equal for text. The tokens of an image share the time and differ in row and column, and the text after it goes on at the start plus the longer side, so positions and places in the cache drift apart. `Sequence::place` computes them, and the kernels look them up by place (`Sequence::rotary`). Which third of them a rotary frequency uses is in `turn` in `attention.metal`.

**Identity.** Two images of the same size have the same tokens. A `Sequence` therefore remembers the SHA-256 of each file with its place and size, and `SessionCache` ends the shared prefix before the first image that differs.

**Files** come from outside. `Image::open` limits the number of pixels, and decodes a file the first time it sees it, because macOS would show what is left of a damaged one without an error. That way a bad image is refused before the request gets its turn.

The kernels work on whole tiles, so the rows that fill up the last one hold what an earlier pass left there. Multiplying by zero does not remove it if it is a NaN. `build/tests/vision` fills the buffers with NaN to find such places.

## State

| | Size | Rewinding |
|---|---|---|
| KV cache of the 10 attention layers and the MTP layer | about 12.7 KB per token | free, it is indexed by position |
| Recurrent state of the 30 linear attention layers, and short convolution histories | 66 MB | needs a snapshot |

During generation the recurrent state stays one pass behind: a pass writes what each token would change, and the next one applies the accepted part first. Taking back wrong drafts is therefore free.

Keys and values are stored as 8-bit integers with one scale per 32 values. The buffers grow with the conversation.

From 2048 tokens on, the model attends to the 512 best blocks of 4 tokens per query, plus the newest ones. That is part of the model, and it is why generation hardly slows down with long contexts.

## Conversation cache

`SessionCache` keeps up to 8 conversations. For a new prompt it finds the one with the longest reusable prefix, then:

1. resumes from the live state, or from the last snapshot inside the shared prefix;
2. copies the prefix to a new session first, if continuing in place would throw away much of another conversation, such as when an agent starts a side request;
3. processes the rest, taking snapshots at the end of the system prompt, before the last user message, at the end of the prompt, and every 16,384 tokens.

At most 12 snapshots are kept. The one that is cheapest to recompute goes first. Caches of the least recently used conversations are freed when the total exceeds one full context plus 65,536 tokens.

## Memory while idle

The weights are copies in ordinary memory, 20 GB, so macOS could only reclaim them by swapping. The server therefore frees them after a while (`Model::sleep`) and reads them again for the next request (`Model::wake`). Sequences and snapshots stay.

The n-gram table is never loaded. Each prompt token needs 48 small reads from it, so a chunk does up to 200,000, from 64 threads: the SSD is only fast with many requests in flight.

## Numerics

Passes of different widths round differently. So do the GPU and the Neural Engine. When two tokens are nearly tied, greedy output can therefore depend on the draft depth, on what was cached, or on whether the Neural Engine was ready yet. Resuming from a snapshot repeats the same computation exactly. The developer tools (`force`, `logits`, `check`) never use it, so their output can be compared between builds.
