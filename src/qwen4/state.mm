// Buffers, sequences and state snapshots.
#include "qwen4/qwen4.h"
#include "qwen4/internal.h"
#include <algorithm>
#include <cstring>

/// Buffers that live only within one stage share one arena of T tokens.
void Qwen4::layoutArena(Scratch& s, MBuf arena, size_t T) {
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

void Qwen4::allocState() {
    auto al = [&](size_t floats) { return MBuf(Metal::get().alloc(floats * F)); };
    const size_t T = kChunk;
    s.x = al(T * 8192); s.nrm = al(T * 8192); s.dn = al(T * 288); s.mxd = al(T * 2048); s.br = al(T * 2048);
    s.idx = al(T * 8); s.sc = al(T * 8); s.sg = al(T);
    s.slot = al(1 + kShared * 8 * (kShared + 2));
    s.ord = al(T * 8); s.inv = al(T * 8); s.task = al(3 * (kParts * 256 + T)); s.args = al(kParts * 6); s.rms = al(T * 4);
    s.plE = al(T * 2048); s.mE = al(T * 2048);
    s.mIds = al(kHidden); s.mOut = al(kStep); s.mBest = al(64);
    s.iq = al(T * 512); s.sel = al(T * 513); s.score = al(kScores);
    s.logits = al((size_t)kShared * cfg.vocab); s.mLog = al(cfg.vocab);
    s.settle = al(2);
    arena = al(T * kArena);
    layoutArena(s, arena, T);
    auto inputs = [&](size_t n) { return Inputs{al(n + 1), MBuf(Metal::get().alloc(n * 16 * 80))}; };
    for (Inputs& i : in) i = inputs(T);
    mixed = inputs(kShared);
    if (flash) {
        drafter.allocState(DFlash::kWindow, kFlashRing);
        // A draft runs while no pass does, so it borrows their buffers.
        const size_t n = DFlash::kQwen4.places;
        drafting.x = s.x; drafting.in = s.nrm; drafting.sums = s.dn; drafting.br = s.br;
        drafting.p = al(n * 2 * DFlash::kQwen4.inter); drafting.q = al(n * 2048); drafting.y = al(n * 2048); drafting.ySums = al(n * 32);
        drafting.act = al(n * DFlash::kQwen4.inter); drafting.actSums = al(n * DFlash::kQwen4.inter / 64);
    }
    enterLane();
}

void Qwen4::enterLane() {
    if (flash) drafter.use(on);
    Live& l = me();
    if (l.par.valid()) return;
    // Some may be there already, if the memory did not suffice the last time.
    auto fill = [](MBuf& b, size_t bytes) { if (!b.valid()) b = Metal::get().allocNow(bytes); };
    if (speculate) fill(l.hidden, (size_t)kHidden * 8192 * F);
    fill(l.in.ids, (kStep + 1) * sizeof(int));
    fill(l.in.rows, (size_t)kStep * 16 * 80);
    for (Ngram& n : l.stepRows) n.fill(-1);
    const size_t nl = layers.size();
    l.gdnState.resize(nl); l.gdnReplay.resize(nl); l.gdnRing.resize(nl); l.idxRaw.resize(nl);
    for (size_t i = 0; i < nl; i++) {
        if (layers[i].full) fill(l.idxRaw[i], (size_t)64 * 128 * F);
        else {
            fill(l.gdnState[i], kGdnState * F);
            fill(l.gdnReplay[i], (size_t)2 * kStep * 32 * 260 * F);
            fill(l.gdnRing[i], (size_t)kConvRing * 8192 * F);
        }
    }
    fill(l.pleRing, (size_t)kPleRing * 8192 * F);
    fill(l.par, 4 * sizeof(int));   // last: it says that the rest is there
}

void Qwen4::clearState() {
    me().replays = 0;
    me().mtpPos = 0;
    for (size_t i = 0; i < layers.size(); i++) {
        if (layers[i].full) continue;
        memset(me().gdnState[i].host(), 0, kGdnState * F);
        memset(me().gdnRing[i].host(), 0, (size_t)kConvRing * 8192 * F);
    }
    // Only the 9 slots before position 0 are read before being written.
    memset((float*)me().pleRing.host() + (size_t)(kPleRing - 9) * 8192, 0, (size_t)9 * 8192 * F);
}

void Qwen4::reset() {
    pos = 0;
    seq->cut(0);
    clearState();
}

void Qwen4::attach(Sequence* to) {
    if (seq == to) return;
    seq = to;
    pos = 0;
    me().replays = 0;
    me().mtpPos = 0;
    dropAhead();   // encoded against the other cache
}

void Qwen4::ensure(int tokens) {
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
template <class Fn> void Qwen4::statePieces(int at, Fn f) const {
    const size_t row = 8192 * F;
    for (size_t i = 0; i < layers.size(); i++) {
        if (layers[i].full) {
            for (int j = 1; j <= 3; j++) f(me().idxRaw[i], (size_t)((at - j) & 63) * 128 * F, 128 * F);
            continue;
        }
        f(me().gdnState[i], 0, kGdnState * F);
        for (int j = 1; j <= 3; j++) f(me().gdnRing[i], ((at - j) & (kConvRing - 1)) * row, row);
    }
    for (int j = 1; j <= 9; j++) f(me().pleRing, ((at - j) & (kPleRing - 1)) * row, row);
    if (!flash) return;
    // What the draft model sees, in runs that do not wrap around. Before the start of the
    // sequence these are leftovers, which nobody reads.
    const int first = (at - DFlash::kWindow) & (kFlashRing - 1), n = std::min(DFlash::kWindow, kFlashRing - first);
    for (int i = 0; i < DFlash::kLayers; i++)
        for (const MBuf& b : {drafter.ringK(), drafter.ringV()}) {
            const size_t layer = i * kFlashRing * drafter.vec();
            f(b, layer + first * drafter.vec(), n * drafter.vec());
            if (n < DFlash::kWindow) f(b, layer, (DFlash::kWindow - n) * drafter.vec());
        }
}

size_t Qwen4::snapBytes() const {
    size_t n = 0;
    statePieces(0, [&](const MBuf&, size_t, size_t bytes) { n += bytes; });
    return n;
}

void Qwen4::encodeState(Cmd& c, MBuf blob, int at, bool save) {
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

void Qwen4::save(MBuf blob) {
    Cmd c;
    c.begin();
    encodeSettle(c);
    encodeState(c, blob, pos, true);
    c.wait();
}

void Qwen4::restore(MBuf blob, int at) {
    check(at <= (int)seq->history.size() && at <= seq->cap, "snapshot beyond the sequence");
    me().replays = 0;
    me().mtpPos = at;
    pos = at;
    seq->cut(at);
    seq->place(at, at + kStep);   // a draft may come next
    Cmd c;
    c.begin();
    encodeState(c, blob, at, false);
    c.wait();
}
