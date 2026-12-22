// Measures the GPU time of every kernel.
#include "qwen4/qwen4.h"
#include "qwen4/internal.h"
#include <algorithm>
#include <cstdio>
#include <cstring>

void Qwen4::profile(int T, int ctx) {
    // A real prompt, whose cache entries are then repeated to fill the context.
    check(T <= kGpuChunk, "prof takes at most 2048 tokens per pass");
    const int n = kGpuChunk;
    std::vector<int> ids(n);
    for (int i = 0; i < n; i++) ids[i] = (11751 + i * 7919) % 200000;
    prefill(ids.data(), n);
    ensure(ctx + T + 3 * kStep);
    for (size_t li = 0; li < layers.size(); li++) {
        if (!layers[li].full) continue;
        auto tile = [&](MBuf& b, size_t per) {
            for (int p = n; p + n <= seq->cap; p += n) memcpy((char*)b.host() + p * per, b.host(), n * per);
        };
        tile(seq->k[li], Sequence::kVec); tile(seq->v[li], Sequence::kVec); tile(seq->pool[li], Sequence::kPool);
    }
    seq->place(0, ctx + T);
    if (T <= kStep) readInputs(me().in, n / 2, T);
    pos = ctx;
    me().replays = 1;
    setPassArgs();
    double sum = 0;
    auto timeOf = [&](Pipe only) {
        double best = 1e9;
        if (only) {   // leaves real routing tables for the expert kernels
            Cmd c;
            c.begin();
            if (T > kStep) for (int li = 0; li < cfg.nLayers; li++) encodeChunk(c, li, T, pos, li > 0);
            else encodeStep(c, me().in, T, {spanOf(on, 0, T, pos + T)}, true);
            c.wait();
        }
        for (int r = 0; r < (T > kStep ? 2 : 8); r++) {
            Cmd c;
            c.only = only;
            c.begin();
            if (T > kStep) for (int li = 0; li < cfg.nLayers; li++) encodeChunk(c, li, T, pos, li > 0);
            else encodeStep(c, me().in, T, {spanOf(on, 0, T, pos + T)}, true);
            c.wait();
            best = std::min(best, c.gpuSeconds());
        }
        return best * 1e3;
    };
    std::vector<std::pair<double, std::string>> rows;
    for (auto& kv : Metal::get().pipes) {
        double ms = timeOf(kv.second);
        if (ms < 0.05) continue;
        rows.push_back({ms, kv.first});
        sum += ms;
    }
    std::sort(rows.rbegin(), rows.rend());
    for (auto& r : rows) printf("  %-14s %7.3f ms\n", r.second.c_str(), r.first);
    printf("  sum %.3f ms, whole pass %.3f ms\n", sum, timeOf(nil));
}
