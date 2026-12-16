// Inputs of a pass: token embeddings and the n-gram table rows.
#include "model/model.h"
#include "model/internal.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>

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
}

/// One step's rows: all reads are queued before the first row is touched, so a
/// cold one costs ~9 us instead of ~110 us of serial page faults.
static void copyRows(const std::vector<NgramRow>& rows, uint8_t* out) {
    for (const NgramRow& r : rows)
        for (const uint8_t* p : {r.w, r.s, r.b}) {
            radvisory a{(off_t)(p - r.base), 64};
            fcntl(r.fd, F_RDADVISE, &a);
        }
    for (const NgramRow& r : rows) {
        memcpy(out, r.w, 64);
        memcpy(out + 64, r.s, 8);
        memcpy(out + 72, r.b, 8);
        out += 80;
    }
}

/// A chunk's rows: up to 200,000 scattered reads. The SSD needs many of them in
/// flight at once, and read() from many threads beats faulting in the mapping
/// (cold: 0.3 s instead of 1.3 s).
static void readRows(const std::vector<NgramRow>& rows, uint8_t* out) {
    constexpr size_t kThreads = 64;
    std::atomic<bool> ok = true;
    std::vector<std::thread> threads;
    for (size_t k = 0; k < kThreads; k++)
        threads.emplace_back([&, k] {
            for (size_t i = rows.size() * k / kThreads; i < rows.size() * (k + 1) / kThreads; i++) {
                const NgramRow& r = rows[i];
                uint8_t* o = out + i * 80;
                if (pread(r.fd, o, 64, r.w - r.base) != 64 || pread(r.fd, o + 64, 8, r.s - r.base) != 8 ||
                    pread(r.fd, o + 72, 8, r.b - r.base) != 8) ok = false;
            }
        });
    for (auto& t : threads) t.join();
    check(ok, "cannot read the n-gram table");
}

/// Fills `to` with the inputs of T tokens of the history: their ids (and the id
/// after them, for the draft head) and their raw n-gram rows.
void Model::readInputs(const Inputs& to, int first, int T) {
    const double t0 = nowSec();
    const std::vector<int>& h = seq->history;
    int* ids = (int*)to.ids.host();
    for (int t = 0; t <= T; t++) {
        ids[t] = first + t < (int)h.size() ? h[first + t] : 0;
        check(ids[t] >= 0 && ids[t] < embed.M, "token id out of range");
    }
    for (auto& L : layers) {
        if (!L.ple.on) continue;
        std::vector<NgramRow> rows((size_t)T * 16);
        ngramRows(L.ple, first, T, rows.data());
        (T <= kStep ? copyRows : readRows)(rows, (uint8_t*)to.rows.host());
    }
    if (T <= kStep) times.host += nowSec() - t0;
}

/// Expands inputs to the residual streams s.x and the n-gram embeddings s.plE.
void Model::encodeInputs(Cmd& c, const Inputs& from, int T) {
    c.bind(pf.embed, {embed.w, embed.sb, from.ids, s.x}, {4});
    c.threads(pf.embed, 512, T, 256);
    c.bind(pf.rows, {from.rows, s.plE}, {});
    c.threads(pf.rows, 32, (size_t)T * 16, 256);
    c.barrier();
}
