// Buffers, sequences and state snapshots.
#include "model/model.h"
#include "model/internal.h"
#include <algorithm>
#include <cstring>

/// Buffers that live only within one stage share one arena of T tokens.
void Model::layoutArena(Scratch& s, MBuf arena, size_t T) {
    auto share = [&](std::initializer_list<std::pair<MBuf*, size_t>> parts) {
        size_t off = 0;
        for (auto& p : parts) { *p.first = arena.at(off * T * F); off += p.second; }
        check(off <= kArena, "scratch arena");
    };
    share({{&s.p, 12352}, {&s.gy, 4096}, {&s.q, 8192}});
    s.qkv = s.q;
    share({{&s.rl, 256}, {&s.sg2, 1024}, {&s.act, 4096}, {&s.sact, 512}, {&s.xout, 16384}, {&s.shd, 2048}});
    share({{&s.plP, 10240}, {&s.plG, 8192}});
    share({{&s.mEn, 2048}, {&s.mEp, 2048}, {&s.mHn, 8192}, {&s.mHp, 8192}});
    share({{&s.up, 8192}});
}

void Model::allocState() {
    auto al = [&](size_t floats) { return MBuf(Metal::get().alloc(floats * F)); };
    const size_t T = kChunk;
    s.x = al(T * 8192); s.nrm = al(T * 8192); s.dn = al(T * 288); s.mxd = al(T * 2048); s.br = al(T * 2048);
    s.idx = al(T * 8); s.sc = al(T * 8); s.sg = al(T);
    s.slot = al(1 + kStep * 8 * 10);
    s.ord = al(T * 8); s.inv = al(T * 8); s.task = al(3 * (kParts * 256 + T)); s.args = al(kParts * 6); s.rms = al(T * 4);
    s.plE = al(T * 2048); s.mE = al(T * 2048);
    s.mIds = al(kHidden); s.mOut = al(kStep); s.mBest = al(64);
    s.iq = al(T * 512); s.sel = al(T * 513); s.score = al(kScores);
    s.logits = al((size_t)kStep * cfg.vocab); s.mLog = al(cfg.vocab);
    s.par = al(4); s.settle = al(2);
    hidden = al((size_t)kHidden * 8192);
    arena = al(T * kArena);
    layoutArena(s, arena, T);
    for (int i = 0; i <= kStepInputs; i++) {
        const size_t n = i == kStepInputs ? kStep : T;
        in[i].ids = al(n + 1);
        in[i].rows = MBuf(Metal::get().alloc(n * 16 * 80));
    }
    for (Ngram& n : stepRows) n.fill(-1);
    const size_t nl = layers.size();
    gdnState.resize(nl); gdnReplay.resize(nl); gdnRing.resize(nl); idxRaw.resize(nl);
    for (size_t i = 0; i < nl; i++) {
        if (layers[i].full) idxRaw[i] = al((size_t)64 * 128);
        else {
            gdnState[i] = al(kGdnState);
            gdnReplay[i] = al((size_t)2 * kStep * 32 * 260);
            gdnRing[i] = al((size_t)kConvRing * 8192);
        }
    }
    pleRing = al((size_t)kPleRing * 8192);
}

void Model::clearState() {
    replays = 0;
    mtpPos = 0;
    for (size_t i = 0; i < layers.size(); i++) {
        if (layers[i].full) continue;
        memset(gdnState[i].host(), 0, kGdnState * F);
        memset(gdnRing[i].host(), 0, (size_t)kConvRing * 8192 * F);
    }
    // Only the 9 slots before position 0 are read before being written.
    memset((float*)pleRing.host() + (size_t)(kPleRing - 9) * 8192, 0, (size_t)9 * 8192 * F);
}

void Model::reset() {
    pos = 0;
    seq->cut(0);
    clearState();
}

void Model::attach(Sequence* to) {
    if (seq == to) return;
    seq = to;
    pos = 0;
    replays = 0;
    mtpPos = 0;
    dropAhead();   // encoded against the other cache
}

void Model::detach(Sequence* q) {
    if (seq != q) return;
    attach(&own);
    reset();
}

void Model::ensure(int tokens) {
    tokens = std::min(tokens, maxSeq + 2 * kStep);
    if (tokens <= seq->cap) return;
    int cap = 8192;
    while (cap < tokens && cap < kGrow) cap *= 2;
    if (cap < tokens) cap = (tokens + kGrow - 1) / kGrow * kGrow;
    cap = std::min(cap, (maxSeq + 2 * kStep + 3) / 4 * 4);
    const size_t nl = layers.size(), used = std::min(pos, seq->cap);
    seq->k.resize(nl); seq->v.resize(nl); seq->pool.resize(nl);
    Metal& mt = Metal::get();
    auto grow = [&](MBuf& b, size_t perToken) {   // one buffer at a time keeps the peak low
        MBuf n = mt.allocNow((size_t)(cap + 384) * perToken);   // passes encoded ahead score whole tiles past the end
        if (b.valid()) memcpy(n.host(), b.host(), (used + 3) / 4 * 4 * perToken);
        mt.release(b);
        b = n;
    };
    for (size_t i = 0; i < nl; i++) {
        if (!layers[i].full) continue;
        grow(seq->k[i], Sequence::kVec);
        grow(seq->v[i], Sequence::kVec);
        grow(seq->pool[i], Sequence::kPool);
    }
    grow(seq->rotary, Sequence::kRotary);
    seq->cap = cap;
    dropAhead();
}

/// Calls f(live buffer, live offset, bytes) for every piece of state at `at`.
template <class Fn> void Model::statePieces(int at, Fn f) const {
    const size_t row = 8192 * F;
    for (size_t i = 0; i < layers.size(); i++) {
        if (layers[i].full) {
            for (int j = 1; j <= 3; j++) f(idxRaw[i], (size_t)((at - j) & 63) * 128 * F, 128 * F);
            continue;
        }
        f(gdnState[i], 0, kGdnState * F);
        for (int j = 1; j <= 3; j++) f(gdnRing[i], ((at - j) & (kConvRing - 1)) * row, row);
    }
    for (int j = 1; j <= 9; j++) f(pleRing, ((at - j) & (kPleRing - 1)) * row, row);
}

size_t Model::snapBytes() const {
    size_t n = 0;
    statePieces(0, [&](const MBuf&, size_t, size_t bytes) { n += bytes; });
    return n;
}

void Model::encodeState(Cmd& c, MBuf blob, int at, bool save) {
    c.finish();
    id<MTLBlitCommandEncoder> e = [c.cb blitCommandEncoder];
    size_t off = blob.off;
    statePieces(at, [&](const MBuf& b, size_t o, size_t bytes) {
        if (save) [e copyFromBuffer:b.b sourceOffset:b.off + o toBuffer:blob.b destinationOffset:off size:bytes];
        else [e copyFromBuffer:blob.b sourceOffset:off toBuffer:b.b destinationOffset:b.off + o size:bytes];
        off += bytes;
    });
    [e endEncoding];
}

void Model::save(MBuf blob) {
    Cmd c;
    c.begin();
    encodeSettle(c);
    encodeState(c, blob, pos, true);
    c.wait();
}

void Model::restore(MBuf blob, int at) {
    check(at <= (int)seq->history.size() && at <= seq->cap, "snapshot beyond the sequence");
    replays = 0;
    mtpPos = at;
    pos = at;
    seq->cut(at);
    seq->place(at, at + kStep);   // a draft may come next
    Cmd c;
    c.begin();
    encodeState(c, blob, at, false);
    c.wait();
}
