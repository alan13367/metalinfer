# Architecture

## Layers

Each layer only depends on the ones below it.

```
main.mm              picks the command
cli/                 options, terminal chat, serve, developer tools
server/              HTTP, the OpenAI protocol, request queue
engine/              conversation cache, sampling, speculative decoding loop
model/               the network: weights, state, passes
text/       gpu/     tokenizer, prompt format, reply parser  |  Metal wrapper
base/                errors, files, JSON, SIMD helpers
```

`text/` knows nothing about the GPU, and neither does the protocol code in `server/`. That is what lets the unit tests run without a model.

| Folder | Files |
|---|---|
| `model/` | `load` reads the checkpoint · `state` buffers and snapshots · `inputs` embeddings and n-gram rows · `prefill` chunks of up to 2048 tokens · `step` passes of 1 to 4 tokens · `draft` the MTP head · `sequence` the KV cache of one conversation · `profile` time per kernel |
| `engine/` | `session_cache` reuse between requests · `generate` the generation loop · `sampler` |
| `server/` | `http` transport · `chat_request` and `chat_reply` the two directions of the protocol · `server` puts them together · `turn_queue`, `stop_filter` |
| `kernels/` | one file per building block, each with its step kernels first and its prefill kernels after. They are joined in the order the Makefile lists, embedded in the binary and compiled at startup. |

## Two paths through the model

**Prefill** handles up to 2048 tokens per pass with matrix kernels. One chunk runs, the next is queued behind it, and a thread reads the n-gram rows of the one after.

**Step** handles 1 to 4 tokens per pass with kernels that read the weights as one contiguous stream, because memory bandwidth is the limit there. The MTP head drafts 2 tokens, and one pass checks them together with the token before. Emitted tokens always come from the model's own logits, so drafts change the speed and not the choice. The next pass is encoded while the current one runs.

## State

| | Size | Rewinding |
|---|---|---|
| KV cache of the 10 attention layers and the MTP layer | about 12.7 KB per token | free, it is indexed by position |
| Recurrent state of the 30 linear attention layers, and short convolution histories | 66 MB | needs a snapshot |

Keys and values are stored as 8-bit integers with one scale per 32 values. The buffers grow with the conversation.

From 2048 tokens on, the model attends to the 512 best blocks of 4 tokens per query, plus the newest ones. That is part of the model, and it is why generation hardly slows down with long contexts.

## Conversation cache

`SessionCache` keeps up to 8 conversations. For a new prompt it finds the one with the longest reusable prefix, then:

1. resumes from the live state, or from the last snapshot inside the shared prefix;
2. copies the prefix to a new session first, if continuing in place would throw away much of another conversation, such as when an agent starts a side request;
3. processes the rest, taking snapshots at the end of the system prompt, before the last user message, at the end of the prompt, and every 16,384 tokens.

At most 12 snapshots are kept. The one that is cheapest to recompute goes first. Caches of the least recently used conversations are freed when the total exceeds one full context plus 65,536 tokens.

## Numerics

Passes of different widths round differently. When two tokens are nearly tied, greedy output can therefore depend on the draft depth or on what was cached. Resuming from a snapshot repeats the same computation exactly.
