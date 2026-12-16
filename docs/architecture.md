# Architecture

## Layers

Each layer only depends on the ones below it.

```
main.mm              picks the command
cli/                 options, terminal chat, serve, background service, agent launcher, developer tools
server/              HTTP, the OpenAI protocol, request queue
engine/              conversation cache, sampling, speculative decoding loop
model/               the network: weights, state, passes
text/       gpu/     tokenizer, prompt format, reply parser  |  Metal wrapper
base/                errors, files, JSON, SIMD helpers
```

`text/` knows nothing about the GPU, and neither does the protocol code in `server/`. That is what lets the unit tests run without a model.

| Folder | Files |
|---|---|
| `model/` | `load` reads the checkpoint · `state` buffers and snapshots · `inputs` embeddings and n-gram rows · `prefill` chunks of up to 2048 tokens · `step` passes of 1 to 8 tokens · `draft` the MTP head · `sequence` the KV cache of one conversation · `profile` time per kernel |
| `engine/` | `session_cache` reuse between requests · `generate` the generation loop · `drafter` chooses the tokens to check · `repeat_finder` · `sampler` |
| `cli/` | `models` finds and names models · `settings` the default model and port · `service` the launchd agent · `launch` runs a coding agent on the server |
| `server/` | `http` transport · `chat_request` and `chat_reply` the two directions of the protocol · `server` puts them together · `turn_queue`, `stop_filter` |
| `kernels/` | one file per building block, each with its step kernels first and its prefill kernels after. They are joined in the order the Makefile lists, embedded in the binary and compiled at startup. |

## Two paths through the model

**Prefill** handles up to 2048 tokens per pass with matrix kernels. One chunk runs, the next is queued behind it, and a thread reads the n-gram rows of the one after.

**Step** handles 1 to 8 tokens per pass with kernels that read the weights as one contiguous stream, because memory bandwidth is the limit there. The dense matrices use the GPU's matrix units, which work on 8 tokens at once, so for them 8 tokens cost about as much as 1. The experts are different: each token picks its own, so a pass reads more of them the wider it is. One pass takes about 11 ms for 1 token, 17 ms for 4 and 21 ms for 8.

That makes long drafts worthwhile when they are likely to be right. `Drafter` takes them from two sources: the MTP head, which costs about 1 ms per token, and an earlier place in the context that continues the last few tokens, which is free. It learns during a generation how often each is right, and extends a draft as long as that should raise the tokens per second. One pass checks the draft together with the token before. Emitted tokens always come from the model's own logits, so drafts change the speed and not the choice. The next pass is encoded while the current one runs.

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

The n-gram table is never loaded. Each prompt token needs 48 small reads from it, so a chunk does about 100,000, from 64 threads: the SSD is only fast with many requests in flight.

## Numerics

Passes of different widths round differently. When two tokens are nearly tied, greedy output can therefore depend on the draft depth or on what was cached. Resuming from a snapshot repeats the same computation exactly.
