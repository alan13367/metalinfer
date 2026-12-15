// Host side of a pass: token embeddings and the n-gram table rows.
#include "model/model.h"
#include "model/internal.h"
#include "base/simd.h"
#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <thread>

static inline float bfAt(const uint8_t* p) { float f; bf16ToF32(p, &f, 1); return f; }

void Model::embedding(int id, float* out) const {
    check(id >= 0 && id < embed.M, "token id out of range");
    const uint8_t* w = (const uint8_t*)embed.w.host() + (size_t)id * 2048;
    const uint8_t* sb = (const uint8_t*)embed.sb.host() + (size_t)id * 128;
    for (int g = 0; g < 32; g++) {
        float sc = bfAt(sb + g * 4), bi = bfAt(sb + g * 4 + 2);
        for (int j = 0; j < 64; j++) out[g * 64 + j] = (float)w[g * 64 + j] * sc + bi;
    }
}

void Model::ngramRows(const PleW& pw, int first, int T, NgramRow* src) const {
    const int eos = cfg.pleEos;
    const std::vector<int>& history = seq->history;
    for (int t = 0; t < T; t++) {
        // The two previous tokens, cut at the last end-of-sequence.
        const int i = first + t;
        int64_t tok[3] = {history[i], eos, eos};
        if (i >= 1 && history[i - 1] != eos) {
            tok[1] = history[i - 1];
            if (i >= 2 && history[i - 2] != eos) tok[2] = history[i - 2];
        }
        int64_t h2 = tok[0] * pw.mult[0] ^ tok[1] * pw.mult[1], h3 = h2 ^ tok[2] * pw.mult[2];
        for (int h = 0; h < 16; h++) {
            int64_t row = (h < 8 ? h2 : h3) % pw.sizes[h] + pw.offs[h];
            long sh = row / pw.shardSize, r = row % pw.shardSize;
            src[t * 16 + h] = {pw.w[sh] + r * 64, pw.s[sh] + r * 8, pw.b[sh] + r * 8, pw.fd[sh], pw.base[sh]};
        }
    }
    // Queue all reads before the first one is touched: a cold row then costs
    // ~9 us instead of ~110 us of serial page faults each.
    for (int i = 0; i < T * 16; i++)
        for (const uint8_t* p : {src[i].w, src[i].s, src[i].b}) {
            radvisory a{(off_t)(p - src[i].base), 64};
            fcntl(src[i].fd, F_RDADVISE, &a);
        }
}

/// Inputs of a prefill chunk: token ids (one extra for the draft head) and the
/// raw n-gram rows. Runs on its own thread while the GPU works on other chunks.
void Model::chunkInputs(int slot, int first, int T) {
    const std::vector<int>& h = seq->history;
    int* ids = (int*)in[slot].ids.host();
    for (int t = 0; t <= T; t++) {
        ids[t] = first + t < (int)h.size() ? h[first + t] : 0;
        check(ids[t] >= 0 && ids[t] < embed.M, "token id out of range");
    }
    uint8_t* out = (uint8_t*)in[slot].rows.host();
    for (auto& L : layers) {
        if (!L.ple.on) continue;
        const int nt = 8, per = (T + nt - 1) / nt;
        std::vector<std::thread> th;
        for (int a = 0; a < T; a += per)
            th.emplace_back([&, a] {
                const int n = std::min(per, T - a);
                std::vector<NgramRow> src((size_t)n * 16);
                ngramRows(L.ple, first + a, n, src.data());
                for (size_t i = 0; i < src.size(); i++) {
                    uint8_t* o = out + ((size_t)a * 16 + i) * 80;
                    memcpy(o, src[i].w, 64);
                    memcpy(o + 64, src[i].s, 8);
                    memcpy(o + 72, src[i].b, 8);
                }
            });
        for (auto& t : th) t.join();
    }
}

/// Inputs of a fused pass over the next T tokens of the history.
void Model::hostInputs(int T) {
    const double t0 = nowSec();
    const int* ids = &seq->history[pos];

    // token embedding, repeated over the 4 residual streams
    for (int t = 0; t < T; t++) {
        float* x = (float*)s.x.host() + (size_t)t * 8192;
        embedding(ids[t], x);
        for (int k = 1; k < 4; k++) memcpy(x + k * 2048, x, 2048 * F);
    }

    for (auto& L : layers) {
        if (!L.ple.on) continue;
        std::vector<NgramRow> src((size_t)T * 16);
        ngramRows(L.ple, pos, T, src.data());
        float* E = (float*)s.plE.host();
        for (size_t n = 0; n < src.size(); n++) {
            for (int g = 0; g < 4; g++) {
                float sc = bfAt(src[n].s + g * 2), bi = bfAt(src[n].b + g * 2);
                for (int j = 0; j < 16; j++) {
                    uint8_t v = src[n].w[g * 16 + j];
                    E[n * 128 + g * 32 + j * 2] = (float)(v & 15) * sc + bi;
                    E[n * 128 + g * 32 + j * 2 + 1] = (float)(v >> 4) * sc + bi;
                }
            }
        }
    }
    times.host += nowSec() - t0;
}
