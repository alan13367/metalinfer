// Buffers, sequences and state snapshots.
#include "glimmer/glimmer.h"
#include <algorithm>
#include <climits>
#include <cstring>

using namespace glimmer;

void Glimmer::allocState() {
    auto al = [](size_t bytes) { return MBuf(Metal::get().alloc(bytes)); };
    const size_t T = kChunk;
    s.x = al(T * kHidden * F);
    s.in = al(T * kHidden * kHalf); s.inSums = al(T * kHidden / 64 * F);
    s.p = al(T * 2 * kInter * F);
    s.act = al(T * kInter * kHalf); s.actSums = al(T * kInter / 64 * F);
    s.q = al(T * kQ * kHalf);
    s.y = al(T * kQ * kHalf); s.ySums = al(T * kQ / 64 * F);
    s.br = al(T * kHidden * F);
    s.logits = al((size_t)kStep * nVocab * F);
    s.ids = al(T * sizeof(int)); s.stepIds = al(kStep * sizeof(int));
    s.line = al(T * sizeof(int));
    for (size_t i = 0; i < T; i++) ((int*)s.line.host())[i] = (int)i;
    if (speculate) drafter.allocState(kChunk);
    enterLane();
}

void Glimmer::enterLane() {
    if (speculate) drafter.use(on);
    Live& l = live[on];
    if (l.par.valid()) return;
    // Some may be there already, if the memory did not suffice the last time.
    auto fill = [](MBuf& b, size_t bytes) { if (!b.valid()) b = Metal::get().allocNow(bytes); };
    fill(l.depth, kStep * sizeof(int));
    fill(l.sees, kStep * sizeof(int));
    l.ringK.resize(layers.size());
    l.ringV.resize(layers.size());
    for (size_t i = 0; i < layers.size(); i++) {
        if (full[i]) continue;
        fill(l.ringK[i], kRing * kVec);
        fill(l.ringV[i], kRing * kVec);
    }
    fill(l.par, sizeof(int));   // last: it says that the rest is there
}

void Glimmer::dropAhead() {
    for (Live& l : live) for (Ahead& a : l.ahead) a = {};
    together = {};
    drafter.drop();
}

void Glimmer::reset() {
    pos = 0;
    seq->cut(0);
}

void Glimmer::attach(Sequence* to) {
    if (seq == to) return;
    seq = to;
    pos = 0;
    dropAhead();   // encoded against the other cache
}

void Glimmer::ensure(int tokens) {
    tokens = std::min(tokens, maxSeq + 2 * kStep);
    if (tokens <= seq->cap) return;
    int cap = 8192;
    while (cap < tokens && cap < kGrow) cap *= 2;
    if (cap < tokens) cap = (tokens + kGrow - 1) / kGrow * kGrow;
    cap = std::min(cap, maxSeq + 2 * kStep);
    const size_t used = std::min(pos, seq->cap);
    seq->vec = kVec;
    seq->k.resize(layers.size());
    seq->v.resize(layers.size());
    Metal& mt = Metal::get();
    auto grow = [&](MBuf& b) {   // one buffer at a time keeps the peak low
        MBuf n = mt.allocNow((size_t)(cap + 8) * kVec);   // keys are read in tiles of 8
        if (b.valid()) memcpy(n.host(), b.host(), used * kVec);
        mt.release(b);
        b = n;
    };
    for (size_t i = 0; i < layers.size(); i++) {
        if (!full[i]) continue;
        grow(seq->k[i]);
        grow(seq->v[i]);
    }
    seq->cap = cap;
    dropAhead();
}

void Glimmer::moveState(int from, int to) {
    auto move = [&](const MBuf& b, size_t base, size_t vec, int mask) {
        memcpy((char*)b.host() + base + (to & mask) * vec, (const char*)b.host() + base + (from & mask) * vec, vec);
    };
    for (size_t i = 0; i < layers.size(); i++) {
        move(full[i] ? seq->k[i] : live[on].ringK[i], 0, kVec, full[i] ? INT_MAX : kRing - 1);
        move(full[i] ? seq->v[i] : live[on].ringV[i], 0, kVec, full[i] ? INT_MAX : kRing - 1);
    }
    for (int i = 0; speculate && i < GlimmerDrafter::kLayers; i++)
        for (const MBuf& b : {drafter.ringK(), drafter.ringV()}) move(b, (size_t)i * kRing * GlimmerDrafter::kVec, GlimmerDrafter::kVec, kRing - 1);
    seq->history[to] = seq->history[from];
}

/// Calls f(live buffer, live offset, blob offset, bytes) for every piece of state
/// at `at`: what the layers with a window, and the draft model, see of the past.
template <class Fn> void Glimmer::statePieces(int at, Fn f) const {
    size_t base = 0;
    auto ring = [&](const MBuf& b, size_t from, size_t vec) {
        for (int p = std::max(0, at - kWindow); p < at;) {   // runs that wrap around in neither buffer
            const int n = std::min(at - p, kWindow - p % kWindow);
            f(b, from + (size_t)(p % kRing) * vec, base + (size_t)(p % kWindow) * vec, n * vec);
            p += n;
        }
        base += kWindow * vec;
    };
    for (size_t i = 0; i < layers.size(); i++) {
        if (full[i]) continue;
        ring(live[on].ringK[i], 0, kVec);
        ring(live[on].ringV[i], 0, kVec);
    }
    if (!speculate) return;
    for (int i = 0; i < GlimmerDrafter::kLayers; i++) {
        ring(drafter.ringK(), (size_t)i * kRing * GlimmerDrafter::kVec, GlimmerDrafter::kVec);
        ring(drafter.ringV(), (size_t)i * kRing * GlimmerDrafter::kVec, GlimmerDrafter::kVec);
    }
}

size_t Glimmer::snapBytes() const {
    size_t n = 0;
    statePieces(kWindow, [&](const MBuf&, size_t, size_t, size_t bytes) { n += bytes; });
    return n;
}

void Glimmer::encodeState(Cmd& c, MBuf blob, int at, bool save) {
    c.finish();
    id<MTLBlitCommandEncoder> e = [c.cb blitCommandEncoder];
    statePieces(at, [&](const MBuf& b, size_t live, size_t off, size_t bytes) {
        if (save) [e copyFromBuffer:b.b sourceOffset:b.off + live toBuffer:blob.b destinationOffset:blob.off + off size:bytes];
        else [e copyFromBuffer:blob.b sourceOffset:blob.off + off toBuffer:b.b destinationOffset:b.off + live size:bytes];
    });
    [e endEncoding];
}

void Glimmer::save(MBuf blob) {
    Cmd c;
    c.begin();
    encodeState(c, blob, pos, true);
    c.wait();
}

void Glimmer::restore(MBuf blob, int at) {
    check(at <= (int)seq->history.size() && at <= seq->cap, "snapshot beyond the sequence");
    pos = at;
    seq->cut(at);
    Cmd c;
    c.begin();
    encodeState(c, blob, at, false);
    c.wait();
}
