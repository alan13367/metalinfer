# Performance notes

What limits the speed, and what was tried without success. What users can expect is in the [README](../README.md#performance).

## Limits

Measured on an M4 Max (32-core GPU, 36 GB), with Qwen4 unless it says otherwise. The GPU reads at most about 378 GB/s from main memory (shared and private buffers alike, measured on a 2 GB stream), so the 2.9 GB a pass reads need at least 7.8 ms.

- **Generation** is bound by memory bandwidth: 7.8 ms per 1-token pass at best, about 11 ms now. The kernels already reach that rate when dispatches overlap (removing the barriers as a timing-only diagnostic gives about 8.4 ms, 352 GB/s); the rest is the drain of 13 to 14 dependent dispatch groups per layer. Capturing it needs a persistent kernel with a device-wide barrier. The lever in the current design is more correct drafts per pass, not faster passes.
- **Muse Glimmer** reads 15.8 GB per pass, so 42 ms at best for one token and 49 ms now; 8 tokens take about 62 ms under sustained load, when the GPU lowers its clock. Prefill is at 11.5 of about 12 TFLOPS in its main kernel: 162 to 184 tok/s through the server, less the warmer the Mac is. Again the lever is more correct drafts.
- **Prefill** of Qwen4 is bound by compute: 1,400 to 1,500 tok/s is realistic for the GPU alone, and about 1,800 is reached with the Neural Engine.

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
| Glimmer: prefill chunks of 1,024 instead of 512 tokens | no difference (172 to 181 tok/s either way) |
| Glimmer: all tiles of tokens visiting the same rows together, to read weights from the cache | no difference |
| Glimmer: matrices on the Neural Engine in the checkpoint's own format, int4 with a scale per 64 columns | runs on the CPU, like int8 per 64 |
| Persistent grid with a contiguous row range per simdgroup | gained 5% on `proj` and 1.7% on `gdn_proj` but starved the wide kernels of simdgroups; net slower in `bench` |
