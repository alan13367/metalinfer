# Performance notes

What limits the speed, and what was tried without success. What users can expect is in the [README](../README.md#performance).

## Limits

Measured on an M4 Max (32-core GPU, 36 GB), with Qwen4 unless it says otherwise. The GPU reads at most about 378 GB/s from main memory (shared and private buffers alike, measured on a 2 GB stream), so the 2.9 GB a pass reads need at least 7.8 ms.

- **Generation** is bound by memory bandwidth: 7.8 ms per 1-token pass at best, about 11 ms now. The kernels already reach that rate when dispatches overlap (removing the barriers as a timing-only diagnostic gives about 8.4 ms, 352 GB/s); the rest is the drain of 13 to 14 dependent dispatch groups per layer. Capturing it needs a persistent kernel with a device-wide barrier. The lever in the current design is more correct drafts per pass, not faster passes.
- **Muse Glimmer** reads 15.8 GB per pass, so 42 ms at best for one token and 49 ms now; 8 tokens take about 62 ms under sustained load, when the GPU lowers its clock. Prefill is at 11.5 of about 12 TFLOPS in its main kernel: 162 to 184 tok/s through the server, less the warmer the Mac is. In a pass of 8 tokens its matrix kernels read 255 to 350 GB/s; if all of them reached 350, it would take 5 ms less. Again the lever is more correct drafts.
- **Long prompts with Muse Glimmer** get slower because 13 of its layers see the whole context. The matrices of a chunk of 512 tokens take 2.5 s at any length; the attention is what grows. It used to wait for memory, because every token read all keys and values by itself (52 GB per layer and chunk at 100,000 tokens). Now 8 tokens share them, with identical results. `prof 512 <context>`, old and new build alternating, two runs each:

  | Context | Attention, before | Now | Whole chunk, before | Now |
  |---|---|---|---|---|
  | 32,000 tokens | 726–737 ms | 422–423 ms | 3.23–3.28 s | 3.03–3.05 s |
  | 100,000 tokens | 1,827–1,871 ms | 1,172–1,173 ms | 4.34–4.36 s | 3.66 s (140 tok/s) |

  The new kernel does about 10 TFLOPS, so what is left is compute.
- **The matrix units** of the GPU do 12.7 to 12.9 TFLOPS at most, measured without any memory access. It is the same in fp16, in fp32 and with both at once, and other arithmetic next to them adds nothing.
- **Prefill** of Qwen4 is bound by compute: 1,400 to 1,500 tok/s is realistic for the GPU alone, and about 1,800 is reached with the Neural Engine. The length of the context hardly matters: at 200,000 tokens the attention and its index take 48 ms more per chunk of 2,048 than at 8,192, about 3%. The clock of the GPU does: the same pass at 200,000 tokens took 1.67 s at first and 2.08 s after some seconds of work.

## Draft trees

Muse Glimmer checks its 7 drafts as a tree instead of a chain. The passes take the same time, and more drafts are right, in tokens per pass:

| | Chain | Tree |
|---|---|---|
| `benchgen 150`, greedy | 3.39 | 3.70 |
| `benchgen 150`, sampled, mean of 3 seeds | 3.25 | 3.50 |
| 300 tokens of new code, greedy | 4.35 | 4.92 |
| Rewriting a file, where nearly all drafts are repetitions | 7.47 | 7.47 |

## Several requests at once

Through the server on AC power, one run each, against the version that answers one request after the other. Greedy, without reasoning; the agents get different short tasks at the same moment.

| | Before | With turns and shared passes |
|---|---|---|
| Qwen4, 2 agents writing 250 tokens each | 3.44 s | 2.81 s |
| Qwen4, 4 agents | 8.30 s, the last one begins after 5.9 s | 5.02 s, after 0.55 s |
| Glimmer, 2 agents writing 120 tokens each | 5.39 s | 4.07 s |
| Glimmer, 4 agents | 13.07 s, the last one begins after 8.6 s | 9.55 s, after 1.1 s |
| Glimmer, 4 agents that only count to 25 | 5.05 s | 5.78 s |
| Qwen4, first word of a short question 1 s after a prompt of 10,816 tokens | 7.20 s | 2.42 s |
| The long prompt itself | 8.08 s | 8.96 s |
| Glimmer, first word of a short question 1 s after a prompt of 1,216 tokens | 4.65 s | 1.71 s |
| The long prompt itself | 5.52 s | 6.38 s |

Text that is easy to guess, like counting, loses: a request alone gets 7 right drafts per pass, and one of four at most one. A pass of 8 unrelated tokens takes 19.7 ms with Qwen4, one of 4 takes 16.0 ms.

With four requests a round of Glimmer takes about 117 ms: 68 for the pass, 37 for four runs of the draft model, 12 for the rest. Not tried: a draft for two of the four in each round, which would leave out half of the draft runs, by calculation 12% more.

## Rejected ideas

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
| Glimmer: draft blocks of 16 tokens, of which the first 7 are used | 3.28 instead of 3.14 tokens per pass, but 4 to 5 ms more per draft: slower |
| Glimmer: passes of 16 tokens, to check longer repetitions | 98 ms with the kernels for 8, 105 and 194 ms with two that read the weights once, against 53 ms for 8 tokens: at that width compute is the limit |
| Glimmer: only the upper 4 bits of the output matrix for drafts | as many accepted, but 0.3 to 0.6 ms less per pass of 66 ms, for 84 MB |
| Glimmer: prefill chunks of 1,024 instead of 512 tokens | no difference (172 to 181 tok/s either way) |
| Glimmer: all tiles of tokens visiting the same rows together, to read weights from the cache | no difference |
| Glimmer: matrices on the Neural Engine in the checkpoint's own format, int4 with a scale per 64 columns | runs on the CPU, like int8 per 64 |
| Glimmer: 4,096 or 4,608 of the 19,968 neurons of each MLP on the CPU's matrix units (Accelerate) | 224 and 220 instead of 198 tok/s for 2,200 tokens, one run each. A run with 5,120 neurons, more than its buffers held, never came back from the GPU and froze the Mac. The overflow alone crashes instead of hanging, so the cause is not known |
| Glimmer: matrices on the Neural Engine in pieces of 64 columns, int4, so that each piece has one scale per row | runs there and is exact, but at 1.75 TFLOPS, against 10.3 for whole rows with one scale: it has to add up 104 partial results |
| Glimmer: 20% of the matrices on the Neural Engine in int8, one scale per row | not built: by calculation at most 25% faster for short prompts and 16% at 100,000 tokens, but 5.4 GB more memory, too much next to 19 GB of model on a Mac with 36 GB |
| Glimmer: attention of prompts where 8 tokens read the same keys in step, without copying them to threadgroup memory | 100 to 104 instead of 84 ms per layer at 100,000 tokens |
| Glimmer: the same with the simdgroups of a threadgroup sharing the keys first and the columns of the values after | 92 ms at best |
| Glimmer: the same with two blocks of keys per read of the queries | 87 ms |
| Glimmer: leaving out blocks of 8 values that hardly count | on 9,000 tokens of code, 0.4% of them are below 2^-20 of the sum so far, and 23% below 2^-13, which loses up to 4% of a row's weight |
| Persistent grid with a contiguous row range per simdgroup | gained 5% on `proj` and 1.7% on `gdn_proj` but starved the wide kernels of simdgroups; net slower in `bench` |
