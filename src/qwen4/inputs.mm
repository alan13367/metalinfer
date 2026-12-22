// Inputs of a pass: token embeddings and the n-gram table rows.
#include "qwen4/qwen4.h"
#include "qwen4/internal.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>

Qwen4::Ngram Qwen4::ngramAt(const std::vector<int>& tokens, int i) const {
    // Cut at the last end-of-sequence.
    const int eos = cfg.pleEos;
    Ngram tok = {tokens[i], eos, eos};
    if (i >= 1 && tokens[i - 1] != eos) {
        tok[1] = tokens[i - 1];
        if (i >= 2 && tokens[i - 2] != eos) tok[2] = tokens[i - 2];
    }
    return tok;
}

void Qwen4::ngramRows(const PleW& pw, const Ngram& tok, NgramRow* out) {
    const int64_t h2 = tok[0] * pw.mult[0] ^ tok[1] * pw.mult[1], h3 = h2 ^ tok[2] * pw.mult[2];
    for (int h = 0; h < 16; h++) {
        int64_t row = (h < 8 ? h2 : h3) % pw.sizes[h] + pw.offs[h];
        long sh = row / pw.shardSize, r = row % pw.shardSize;
        out[h] = {pw.w[sh] + r * 64, pw.s[sh] + r * 8, pw.b[sh] + r * 8, pw.fd[sh], pw.base[sh]};
    }
}

/// Reads the rows of n tokens of the next step, from its token `first` on. Those
/// that draft() has read already are kept: the same 3 tokens have the same rows.
void Qwen4::readStepRows(const Ngram* tok, int first, int n) {
    for (auto& L : layers) {
        if (!L.ple.on) continue;
        NgramRow rows[kStep * 16];
        int missing[kStep], m = 0;
        for (int t = first; t < first + n; t++) {
            if (me().stepRows[t] == tok[t - first]) continue;
            ngramRows(L.ple, tok[t - first], rows + m * 16);
            missing[m++] = t;
        }
        // All reads of a token are queued before its first row is touched, so a cold one
        // costs ~9 us instead of ~110 us of serial page faults. The GPU waits for a pass
        // with many drafts meanwhile, so several cores share them.
        auto read = [&](int k) {
            for (int i = k * 16; i < (k + 1) * 16; i++) for (const uint8_t* p : {rows[i].w, rows[i].s, rows[i].b}) {
                radvisory a{(off_t)(p - rows[i].base), 64};
                fcntl(rows[i].fd, F_RDADVISE, &a);
            }
            uint8_t* out = (uint8_t*)me().in.rows.host() + missing[k] * 16 * 80;
            for (const NgramRow* r = rows + k * 16; r < rows + (k + 1) * 16; r++, out += 80) {
                memcpy(out, r->w, 64);
                memcpy(out + 64, r->s, 8);
                memcpy(out + 72, r->b, 8);
            }
        };
        if (m < 3) for (int k = 0; k < m; k++) read(k);
        else dispatch_apply(m, DISPATCH_APPLY_AUTO, ^(size_t k) { read((int)k); });
        for (int k = 0; k < m; k++) me().stepRows[missing[k]] = tok[missing[k] - first];
    }
}

/// A chunk's rows: up to 200,000 scattered reads. The SSD needs many of them in
/// flight at once, and read() from many threads beats faulting in the mapping
/// (cold: 0.3 s instead of 1.3 s).
static void readScattered(const std::vector<NgramRow>& rows, uint8_t* out) {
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

/// Fills `to` with the ids of T tokens of the history, and the id after them for the
/// draft head.
void Qwen4::readIds(const Inputs& to, int first, int T) {
    const std::vector<int>& h = seq->history;
    int* ids = (int*)to.ids.host();
    for (int t = 0; t <= T; t++) {
        ids[t] = first + t < (int)h.size() ? h[first + t] : 0;
        check(ids[t] >= 0 && ids[t] < embed.M, "token id out of range");
    }
}

/// The same with their raw n-gram rows.
void Qwen4::readInputs(const Inputs& to, int first, int T) {
    readIds(to, first, T);
    readRows(to, first, T);
}

void Qwen4::readRows(const Inputs& to, int first, int T) {
    const double t0 = nowSec();
    const std::vector<int>& h = seq->history;
    if (T <= kStep) {
        Ngram tok[kStep];
        for (int t = 0; t < T; t++) tok[t] = ngramAt(h, first + t);
        readStepRows(tok, 0, T);
        times.host += nowSec() - t0;
        return;
    }
    for (auto& L : layers) {
        if (!L.ple.on) continue;
        std::vector<NgramRow> rows((size_t)T * 16);
        for (int t = 0; t < T; t++) ngramRows(L.ple, ngramAt(h, first + t), &rows[(size_t)t * 16]);
        readScattered(rows, (uint8_t*)to.rows.host());
    }
}

/// Expands the n-gram rows of the T tokens of a pass to their embeddings, s.plE.
void Qwen4::encodeRows(Cmd& c, const Inputs& from, int T) {
    c.bind(pf.rows, {from.rows, s.plE}, {});
    c.threads(pf.rows, 32, (size_t)T * 16, 256);
    c.barrier();
}

/// Expands the ids of the T tokens of a pass to the residual streams s.x.
void Qwen4::encodeInputs(Cmd& c, const Inputs& from, int T, const Spans& spans) {
    c.bind(pf.embed, {embed.w, embed.sb, from.ids, s.x}, {4});
    c.threads(pf.embed, 512, T, 256);
    c.barrier();
    // The placeholders of a picture get its embeddings. The n-gram table has
    // seen them as tokens, so there they stay what they are. The lane in use need
    // not be in the pass: it may have stopped in the middle of a picture.
    for (const Span& n : spans) {
        const int at = posOf(n.lane);
        for (const Sequence::Picture& p : seqOf(n.lane)->pictures) {
            const int first = std::max(p.at, at), last = std::min(p.end(), at + n.T);
            if (first >= last) continue;
            c.bind(pf.image, {vision.embeddings(p.id).at((size_t)(first - p.at) * 2048 * 2), s.x.at((size_t)(n.first + first - at) * 8192 * F)}, {});
            c.threads(pf.image, 2048, last - first, 256);
        }
    }
    c.barrier();
}
