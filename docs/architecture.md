# Architecture

Limits, measurements and rejected ideas are in [performance.md](performance.md).

## Layers

Each layer only depends on the ones below it.

```
main.cpp             picks the command
cli/                 options, terminal chat, serve, background service, agent launcher, developer tools
server/              HTTP, the OpenAI protocol, turns of the requests
engine/              conversation cache, sampling, speculative decoding loop
qwen4/    glimmer/   the networks: weights, state, passes; one folder per family of models
model/               what they have in common: the interface, the KV cache, the weight files
text/       gpu/     tokenizer, prompt formats, reply parsers  |  Metal and Neural Engine wrappers
image/               reads image files and resizes them
base/                errors, files, JSON, base64, SIMD helpers
```

`text/` knows nothing about the GPU, and neither does the protocol code in `server/`. That is what lets the unit tests run without a model.

| Folder | Files |
|---|---|
| `model/` | `model` the interface `Model` that the rest of the engine uses · `sequence` the KV cache of one conversation · `weights` reads safetensors and rearranges matrices for the kernels · `dflash` the draft model DFlash-2, for both families · `dense_ops` picks the kernel for a product with a matrix of 4 to 6 bits |
| `qwen4/` | `load` reads the checkpoint · `state` buffers and snapshots · `inputs` embeddings and n-gram rows · `prefill` chunks of up to 4096 tokens · `offload` the part of prefill that runs on the Neural Engine · `step` passes of 1 to 8 tokens, or 24 for several requests · `draft` the draft model or the MTP head · `vision` the vision tower · `profile` time per kernel |
| `glimmer/` | `load` · `state` · `pass` passes of every width · `vision` the vision tower |
| `text/` | `family` recognises a checkpoint by its config.json · `tokenizer` · `chat_format` the interface to a family's conversation format · `qwen4_format`, `glimmer_format` write prompts · `qwen4_reply`, `glimmer_reply` take replies apart |
| `engine/` | `session_cache` reuse between requests · `generate` the generation loop · `drafter` chooses the tokens to check · `repeat_finder` · `sampler` |
| `cli/` | `models` finds and names models · `settings` the default model and port · `service` the launchd agent · `launch` runs a coding agent on the server |
| `server/` | `http` transport · `chat_request` and `chat_reply` the two directions of the protocol · `server` puts them together · `console` what the terminal shows · `turn_queue` who has the model, `stop_filter` |
| `kernels/` | one file per building block, each with its step kernels first and its prefill kernels after. They are joined in the order the Makefile lists, embedded in the binary and compiled at startup. |

## Adding a family of models

1. Recognise its config.json in `text/family.cpp`, strictly: kernels for other shapes would give garbage.
2. Write a `ChatFormat`: the prompt, the reply parser and the tokens that end a reply. Compare it with the model's own template, token by token.
3. Subclass `Model` in a folder of its own, and create it in `loadModel` (`cli/session.mm`).
4. Compare its logits with MLX at fp32, see `tests/model/README.md`.

Sessions, sampling, drafting, the server and the commands work through these interfaces and need no change.

The next sections, up to Images, are about Qwen4. Muse Glimmer has one of its own.

## Two paths through the model

**Prefill** handles up to 4096 tokens per pass with matrix kernels, or 2048 on the GPU alone. One chunk runs, the next is queued behind it, and a thread reads the n-gram rows of the one after. The kernels for prompts work on tiles of 128 and 32 tokens; for the rest and for short prompts, `Tiled` picks others with tiles of 16 or 8. The state before the last token is worth keeping for the next request, so the last chunk leaves the linear attention's update for that token pending, as a pass of generation does, instead of ending one token early. Compute is the limit here, so the Neural Engine helps; the next section describes how.

**Step** handles 1 to 8 tokens per pass with kernels that read the weights as one contiguous stream, because memory bandwidth is the limit there. The dense matrices use the GPU's matrix units, which work on 8 tokens at once, so for them 8 tokens cost about as much as 1. The experts are different: each token picks its own, so a pass reads more of them the wider it is. One pass takes about 11 ms for 1 token, 17 ms for 4 and 21 ms for 8.

On an M4 Max the GPU reads at most about 378 GB/s from main memory (shared and private buffers alike, measured on a 2 GB stream), so the 2.94 GB one pass reads need at least 7.8 ms. The kernels reach that rate when dispatches are allowed to overlap: with the barriers removed a 1-token pass runs in about 8.4 ms. The remaining 2.7 ms is the drain of 13 to 14 dependent dispatch groups per layer. Removing it would need a persistent kernel with a device-wide barrier, which the step path does not use.

That makes long drafts worthwhile when they are likely to be right. `Drafter` takes them from two sources: the model, and an earlier place in the context that continues the last few tokens, which is free. It learns during a generation how often each is right, knows what passes and drafts cost from `Model::costs`, and extends a draft as long as that should raise the tokens per second. One pass checks the draft together with the token before. Emitted tokens always come from the model's own logits, so drafts change the speed and not the choice. The next pass is encoded while the current one runs.

Every pass starts with the n-gram rows of its tokens, 16 per token, which the CPU copies from the file: about 0.2 ms per token. The GPU begins with what needs no rows, the part before the first n-gram layer. `Model::draft` hides most of the rest with the MTP head. The GPU signals each draft as soon as it is picked, and the CPU reads that token's rows while the GPU works on the next one. The draft model's drafts all arrive at once, so several cores read their rows.

**The model's drafts** come from DFlash-2 if its files are there, and else from the MTP head, which costs about 1 ms per token. DFlash-2 is described with Muse Glimmer below. The one for Qwen4 is smaller and differs in three ways:

- It sees what the attention or recurrent part of the next layer reads, after the hyper-connection, and not the stream between two layers. `encodeTap` keeps that in every pass. Of a chunk of a prompt only the last 2,048 tokens count, because it sees no more.
- Its block is causal: a place sees only the ones before it.
- Its files are bf16. `WeightStore` rounds the matrices to 6 bits while loading, so that they use the same kernels.

It drafts 7 tokens in about 2 ms, but checking all of them would not pay, because each reads experts of its own. `Drafter` therefore keeps the first ones, as many as should give the most tokens per second. For that `Model::draft` says how likely the reply is to get to each. To save time it only proposes the first 131,072 tokens of the vocabulary, and the last 512, where the marks around tool calls and reasoning are. With the draft model the MTP layer is not loaded and prompts do not run it.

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

An image becomes a grid of tokens of 32x32 pixels, or 28x28 for Muse Glimmer: the grid and the resize filter of a family are in its `ImageStyle`. In the prompt they are placeholders, all the same token. `Qwen4Format` puts in as many as the image needs and notes where they are (`ImageSpan`). It knows that from the size in the file's header.

`Vision::look` turns the pixels into one embedding per token: 27 transformer blocks over patches of 16x16 pixels, then a merger that joins 2x2 of them. It runs on the GPU before the prefill, in fp32 except for the queries, keys and values, and borrows its buffers. Its weights, 0.9 GB, are read when a prompt brings a new image, which takes less than 0.1 s from the page cache, and are freed after it. Up to 128 MB of embeddings are kept, in case a conversation has to be read again, and more only while a prompt that waits for its next turn still needs them. In prefill, `pf_image` writes them over those of the placeholders.

Every patch attends to every other, so the time grows faster than the number of pixels. That, and not the memory, is the reason for the limit of 1.5 megapixels.

**Positions** are three numbers per token: time, row and column. They are equal for text. The tokens of an image share the time and differ in row and column, and the text after it goes on at the start plus the longer side, so positions and places in the cache drift apart. `Sequence::place` computes them, and the kernels look them up by place (`Sequence::rotary`). Which third of them a rotary frequency uses is in `turn` in `attention.metal`.

**Identity.** Two images of the same size have the same tokens. A `Sequence` therefore remembers the SHA-256 of each file with its place and size, and `SessionCache` ends the shared prefix before the first image that differs.

**Files** come from outside. `Image::open` limits the number of pixels, and decodes a file the first time it sees it, because macOS would show what is left of a damaged one without an error. That way a bad image is refused before the request gets its turn.

The kernels work on whole tiles, so the rows that fill up the last one hold what an earlier pass left there. Multiplying by zero does not remove it if it is a NaN. `build/tests/vision` fills the buffers with NaN to find such places.

## Muse Glimmer

52 layers of attention and a wide MLP, with no experts: every token needs all 27 billion weights. Three layers of four see the last 2,048 tokens, the fourth sees everything and has no positions.

**Matrices** are nearly all of the work, so one kernel decides the speed. `kernels/dense.metal` describes its layout: each lane of a simdgroup finds its share of 8 rows by 64 columns in 8 consecutive bytes, with the sign bit flipped so that the values are centred. The products are summed in fp16 over the 64 columns that share a scale, and from there on in fp32. The bias of a group only needs the sum of its inputs, which whoever writes the inputs adds up (`put_input`). Matrices of 5 and 6 bits keep the bits below the upper 4 in a second buffer. The loader rearranges all of this from 12 threads while it reads.

The same kernel serves both paths, with different tiles: 64 rows by 32 tokens for prompts, where it reaches 11.5 TFLOPS, and 8 tokens with several simdgroups per row for generation. One token has a kernel without matrix units, which gets its speed from memory alone.

**Attention** of a prompt would be bound by memory in the layers that see everything: with 100,000 tokens of context, each token of a chunk needs 100 MB of keys and values per layer. So in `gl_attn_many` 8 tokens go through them together, one per simdgroup, and share a copy in threadgroup memory. Each of them stops at its own last key, because the ones after it may not be written yet.

**Time.** A pass reads 15.8 GB, so one token takes 49 ms. Up to 8 tokens take 54 ms, and about 62 once the GPU has been busy for a while. That is why drafts always fill a pass.

**Drafts** come from DFlash-2, a model of 5 layers. Unlike an MTP head it guesses a whole block at once: the last token and 7 masks go in, with the streams that the large model left after 5 of its layers as context, and 16 candidates come out for each place. A small table of which token follows which then scores them, on the CPU. A block takes 8 to 9 ms.

**A tree of drafts.** After the first wrong draft of a chain, the rest of the pass is wasted. So the 7 drafts are a tree: `DFlash::grow` adds the token that is likeliest to be reached until 7 are together, which is a second choice where the draft model is unsure, and a longer chain where it is sure. The pass takes no longer than for a chain. For each token `gl_prep` gets its depth, which is its position, and `gl_attn` a mask of the tokens before it in its branch. In the caches a token is still stored by its place in the pass, so `commit` moves the accepted ones together if they are not the first. Only models whose `branches()` is true get trees; Qwen4's recurrent layers need a chain.

**Sampling.** A draft of the likeliest tokens would often miss at temperature 1, where the model itself picks others. So both use the same `Dice`: the random part of the choice depends only on the seed, the place in the reply and the token (the Gumbel-max trick). Where the two distributions are alike, so are the tokens. The tree ranks its candidates with that noise included. What is emitted is still the model's own choice, with the same chances as without drafts.

**Prompts.** In all chunks but the last, the last layer only computes its keys and values, since nothing reads the rest.

**State.** The layers with a window, and the draft model, keep the last 4,096 positions in rings that belong to the model; a snapshot copies the 2,048 that can still be seen, 124 MB with the draft model. The other 13 layers keep 13 KB per token in the sequence, in fp16. A chunk is shorter than the part of the ring that nobody sees, so snapshots can be taken anywhere in it afterwards, and chunks need not end at the marks.

**Pictures.** The checkpoint's vision tower turns a picture into one embedding per token, and a token covers 28x28 pixels: patches of 14x14, four of them merged, with the layers marked `full_attention` seeing the whole picture and the others a window of 32x32 patches. It runs on the GPU alone before the prefill, in fp32 except for the queries, keys and values. Its weights, 3.8 GB, are read when a prompt brings a new picture and freed after it, as in Qwen4. `GlimmerVision` checks the tower against `config.json`, and `encodePass` writes the embeddings over the placeholders.

**The Neural Engine** is not used. It was fast enough in a test, 7 to 9 TFLOPS, but Core ML only keeps matrices there that have one scale per row. This checkpoint has one per 64 values, and in that format the product ran on the CPU. Copies in fp16 would take 5.4 GB for every tenth of the model, and in int8, with less accuracy, half of that.

## State of Qwen4

| | Size | Rewinding |
|---|---|---|
| KV cache of the 10 attention layers and, without a draft model, the MTP layer | about 12.7 KB per token | free, it is indexed by position |
| What the draft model sees, the last 2,048 tokens of a ring of 4,096 | 10 MB | free, but a snapshot has a copy |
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

## Several requests at once

Up to 4 requests can be under way, each on a thread of its own. It holds a session, which the others neither continue nor free (`SessionCache::Use`), and a **lane** of the model. A lane has everything that belongs to one live sequence: position, recurrent state, rings, and the passes encoded in advance. `Model::use` picks the lane that all other functions are about. The first request always gets lane 0, and the memory of the others, 380 MB each for Qwen4 and 250 MB for Muse Glimmer, is taken when they are first needed.

**Turns.** One thread uses the model at a time, and `TurnQueue` decides which. While a request reads its prompt, it asks after every chunk whether another one is due: one that had the model for at least half a second less. A new request starts half a second below the least time that any other has had, so it goes next, but does not catch up on what the others had before. It has to wait if 4 are under way or the caches would not fit, with that of the conversation it branches off from, and also while another request is still reading a beginning that both have in common, so that this is only read once.

**Shared passes.** A pass of 8 tokens takes much less time than several shorter ones, whether its tokens belong together or not. So requests that write their replies do not run their steps themselves. They divide the places, 8 for Muse Glimmer and 24 for Qwen4 with its draft model (`Model::widest`) but at most 8 each, draft, and hand in their tokens with `TurnQueue::share`. Once all have done so, the thread of one of them runs `Model::stepAll`, and each reads its logits in its next turn. With a draft model they do not draft themselves, but hand in a `Drafting`. The thread that runs the pass first calls `Model::draftAll`, one run of the draft model for all of them: its places, 8 for Muse Glimmer and 32 for Qwen4, are divided into blocks that do not see each other. The places left in the pass then go to the likeliest drafts, whoever they belong to, and the pass gets the width that promises the most tokens for its time. Nothing else may run before all have, because it would overwrite the logits. Chunks of prompts go in between two such passes.

In a shared pass the matrix products and the experts treat all tokens alike. Only attention, the linear recurrence with its convolution, and the n-gram layer run once per lane, on that lane's rows and caches. Above 8 tokens the dense matrices use the kernels for prompts, and the experts keep those of generation, because memory is still their limit. A request that writes alone uses the same passes as before.

Prompts are not read in shared passes: they fill whole chunks already, and compute is the limit there.

## Memory while idle

The weights are copies in ordinary memory, 19 to 20 GB, so macOS could only reclaim them by swapping. The server therefore frees them after a while (`Model::sleep`) and reads them again for the next request (`Model::wake`). Sequences and snapshots stay.

Qwen4's n-gram table is never loaded. Each prompt token needs 48 small reads from it, so a chunk does up to 200,000, from 64 threads: the SSD is only fast with many requests in flight.

## Numerics

Passes of different widths round differently. So do the GPU and the Neural Engine. When two tokens are nearly tied, greedy output can therefore depend on the draft depth, on what was cached, or on whether the Neural Engine was ready yet. So can resuming from a snapshot, because the chunks are cut differently then. The developer tools (`force`, `logits`, `check`) never use it, so their output can be compared between builds.
