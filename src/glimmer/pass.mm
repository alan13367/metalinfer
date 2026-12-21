// The passes: up to kStep tokens to generate, chunks of up to kChunk to read.
#include "glimmer/glimmer.h"
#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace glimmer;

void Glimmer::encodeLayer(Cmd& c, int li, int T, Arg at, bool cacheOnly) {
    const Layer& L = layers[li];
    // Adds the output of the layer before, whose MLP wrote it to s.br.
    const MBuf before = li ? layers[li - 1].postMlp : L.preAttn;
    c.run(ps.norm, {s.x, s.br, before, L.preAttn, s.in, s.inSums}, {li ? 2 : 0}, T, 4);
    c.barrier();
    const int tap = speculate ? drafter.tapAfter(li - 1) : -1;
    if (tap >= 0) c.run(ps.tap, {s.x, drafter.taps, drafter.tapSums}, {tap}, (size_t)T * 13, 4);
    if (!cacheOnly) {   // else the queries are leftovers, which nobody reads
        ops.run(c, L.q, s.in, s.inSums, s.p, kProj, T);
        ops.run(c, L.gate, s.in, s.inSums, s.p.at(kQ * F), kProj, T);
    }
    ops.run(c, L.k, s.in, s.inSums, s.p.at(2 * kQ * F), kProj, T);
    ops.run(c, L.v, s.in, s.inSums, s.p.at((size_t)(2 * kQ + kKV * kHeadDim) * F), kProj, T);
    c.barrier();
    const bool all = full[li], many = T > kStep;
    const int mask = all ? 0x7fffffff : kRing - 1;
    const MBuf k = all ? seq->k[li] : ringK[li], v = all ? seq->v[li] : ringV[li];
    c.run(ps.prep, {s.p, ropeFreq, s.q, k, v}, {at, !all, mask, many ? s.line : s.depth}, (size_t)T * 17, 2);
    c.barrier();
    if (cacheOnly) return;
    c.run(many ? ps.attnMany : ps.attnStep, {s.q, k, v, s.p, s.y, s.ySums}, {at, all ? 0 : kWindow, mask, s.depth, s.sees}, (size_t)T * (many ? 2 : 4), many ? 1 : 4);
    c.barrier();
    ops.run(c, L.o, s.y, s.ySums, s.br, kHidden, T);
    c.barrier();
    c.run(ps.norm, {s.x, s.br, L.postAttn, L.preMlp, s.in, s.inSums}, {1}, T, 4);
    c.barrier();
    ops.run(c, L.mlpGate, s.in, s.inSums, s.p, 2 * kInter, T);
    ops.run(c, L.up, s.in, s.inSums, s.p.at(kInter * F), 2 * kInter, T);
    c.barrier();
    c.run(ps.act, {s.p, s.act, s.actSums}, {}, (size_t)T * 39, 4);
    c.barrier();
    ops.run(c, L.down, s.act, s.actSums, s.br, kHidden, T);
    c.barrier();
}

void Glimmer::encodePass(Cmd& c, MBuf ids, int T, Arg at, int wanted, const std::vector<ImageSpan>& images) {
    c.run(ps.embed, {embed.w, embed.sb, ids, s.x}, {embed.bits, 1}, T, 4);
    c.barrier();
    for (const ImageSpan& i : images) {
        const int first = std::max(i.at, pos), last = std::min(i.end(), pos + T);
        if (first >= last) continue;
        c.bind(ps.image, {vision.embeddings(*i.image).at((size_t)(first - i.at) * kHidden * kHalf), s.x.at((size_t)(first - pos) * kHidden * F)}, {});
        c.threads(ps.image, kHidden / 4, last - first, 256);
    }
    c.barrier();
    for (size_t li = 0; li < layers.size(); li++) {
        encodeLayer(c, (int)li, T, at, !wanted && li + 1 == layers.size());
        // Long passes run for seconds: in pieces, the screen gets its turn.
        if (T > kStep && li % 4 == 3 && !c.only) c.split();
    }
    if (wanted) {
        c.run(ps.norm, {s.x, s.br, layers.back().postMlp, finalNorm, s.in, s.inSums}, {2}, T, 4);
        c.barrier();
        const size_t first = T - wanted;
        ops.run(c, lmHead, s.in.at(first * kHidden * kHalf), s.inSums.at(first * kHidden / 64 * F), s.logits, nVocab, wanted);
        c.barrier();
        c.bind(ps.limit, {s.logits}, {nVocab / 4});
        c.threads(ps.limit, nVocab / 4, wanted, 256);
        c.barrier();
    }
    if (speculate) drafter.encodeContext(c, T, at, T > kStep ? s.line : s.depth, s.br, s.in, s.inSums, s.p, ropeFreq);
}

bool Glimmer::look(const std::vector<ImageSpan>& images, int end, const PrefillHooks* hooks) {
    // The weights of the tower go in any case, also when a picture is damaged.
    struct Rest { GlimmerVision* v; ~Rest() { if (v) v->rest(); } } rest{nullptr};
    for (const ImageSpan& i : images) {
        if (i.end() <= pos || i.at >= end || vision.ready(*i.image)) continue;
        rest.v = &vision;
        vision.look(*i.image);
        if (hooks && hooks->progress && !hooks->progress(pos)) return false;
    }
    return true;
}

bool Glimmer::prefill(const int* ids, int n, const PrefillHooks* hooks, const std::vector<ImageSpan>& images) {
    const int end = pos + n;
    check(n > 0 && end <= maxSeq, "sequence too long");
    check(images.empty() || sees(), "this model cannot see images");
    if (!look(images, end, hooks)) return false;   // before anything else changes
    ensure(end + 3 * kStep);
    seq->cut(pos);
    seq->append(ids, n, images);
    setTree(nullptr);   // the last chunk may be as short as a step
    bool done = true;
    for (bool ok = true; pos < end && ok;) @autoreleasepool {
        const int e = std::min(pos + kChunk, end), T = e - pos;
        memcpy(s.ids.host(), seq->history.data() + pos, T * sizeof(int));
        Cmd c;
        c.begin();
        encodePass(c, s.ids, T, pos, e == end, images);
        // The caches still hold the state at any place in this chunk, so it need not
        // end at the marks.
        if (hooks && hooks->snapshot) {
            std::vector<int> at = {e};
            for (int m : hooks->marks) if (m > pos && m < e) at.push_back(m);
            std::sort(at.begin(), at.end());
            for (int p : at) if (const MBuf blob = hooks->snapshot(p); blob.valid()) encodeState(c, blob, p, true);
        }
        try {
            c.wait();
        } catch (...) {
            seq->cut(pos);
            throw;
        }
        pos = e;
        ok = !hooks || !hooks->progress || hooks->progress(pos);
        if (!ok) seq->cut(pos);
        done = ok;
    }
    vision.trim();
    return done;
}

void Glimmer::setTree(const int* after) {
    int* depth = (int*)s.depth.host();
    uint32_t* sees = (uint32_t*)s.sees.host();
    depth[0] = 0;
    sees[0] = 1;
    for (int t = 1; t < kStep; t++) {
        const int from = after ? after[t] : t - 1;
        depth[t] = depth[from] + 1;
        sees[t] = sees[from] | 1u << t;
    }
}

void Glimmer::step(const int* ids, int T, const int* after) {
    check(T >= 1 && T <= kStep && pos + T <= maxSeq + kStep, "bad step");
    ensure(pos + 3 * kStep);
    seq->cut(pos);
    seq->append(ids, T);
    memcpy(s.stepIds.host(), ids, T * sizeof(int));
    setPos();
    int from[kStep];
    for (int t = 0; t < kStep; t++) {
        from[t] = after && t < T ? after[t] : t - 1;
        check(t == 0 || (from[t] >= 0 && from[t] < t), "bad tree of drafts");
    }
    setTree(from);
    // The next pass of the same width is encoded while the GPU is busy.
    Ahead& a = ahead[T];
    auto encode = [&] {
        a.cmd = Cmd();
        a.cmd.begin();
        encodePass(a.cmd, s.stepIds, T, s.par, T);
        a.cmd.finish();
        a.ready = true;
    };
    if (!a.ready) encode();
    Cmd c = a.cmd;
    const double t0 = nowSec();
    c.commitSignal();
    encode();
    // Timers fire late by up to a few ms: back off after waking too late, creep
    // up otherwise.
    const bool early = c.waitSignal(t0 + napSec[T]);
    const double dt = nowSec() - t0;
    napSec[T] = early ? std::min(napSec[T] + dt * 0.01, dt * 0.9) : napSec[T] * 0.9;
    times.step += dt;
    if (lastPass.cb) times.gpu += lastPass.gpuSeconds();   // complete by now, unlike this one
    lastPass = c;
    stepT = T;
}

void Glimmer::commit(int accepted, const int* path) {
    check(accepted >= 1 && accepted <= stepT, "bad accept count");
    // Upwards, so that nothing is overwritten that still has to move.
    for (int i = 0; path && i < accepted; i++) {
        check(path[i] < stepT && (i ? path[i] > path[i - 1] : path[i] == 0), "bad path of drafts");
        if (path[i] != i) moveState(pos + path[i], pos + i);
    }
    pos += accepted;
    seq->cut(pos);
    stepT = 0;
}

int Glimmer::draft(int next, int* out, int k, const Dice& dice, int place, int* after) {
    if (!speculate || k < 1) return 0;
    const double t0 = nowSec();
    setPos();
    k = drafter.draft(next, out, after, k, dice, place, {embed, lmHead, s.x, s.in, s.inSums, s.p, s.act, s.actSums, s.q, s.y, s.ySums, s.br, ropeFreq, s.par});
    times.draft += nowSec() - t0;
    return k;
}

void Glimmer::profile(int T, int ctx) {
    check(T >= 1 && T <= kChunk, "prof takes at most 512 tokens per pass");
    ensure(ctx + T + 3 * kStep);
    int* ids = (int*)s.ids.host();
    for (int i = 0; i < T; i++) ids[i] = (11751 + i * 7919) % 200000;
    pos = ctx;
    setTree(nullptr);
    auto timeOf = [&](Pipe only) {
        double best = 1e9;
        for (int r = 0; r < (T > kStep ? 2 : 6); r++) {
            Cmd c;
            c.only = only;
            c.begin();
            encodePass(c, s.ids, T, pos, T > kStep ? 1 : T);
            c.finish();
            [c.cb commit];
            [c.cb waitUntilCompleted];
            double sec = c.gpuSeconds();
            for (auto& p : c.parts) sec += p.GPUEndTime - p.GPUStartTime;
            c.wait();
            best = std::min(best, sec);
        }
        return best * 1e3;
    };
    std::vector<std::pair<double, std::string>> rows;
    double sum = 0;
    for (auto& kv : Metal::get().pipes) {
        const double ms = timeOf(kv.second);
        if (ms < 0.05) continue;
        rows.push_back({ms, kv.first});
        sum += ms;
    }
    std::sort(rows.rbegin(), rows.rend());
    for (auto& r : rows) printf("  %-18s %8.3f ms\n", r.second.c_str(), r.first);
    printf("  sum %.3f ms, whole pass %.3f ms\n", sum, timeOf(nil));
    if (!speculate) return;
    int out[kStep];
    for (int i = 0; i < 4; i++) { times.draft = 0; draft(ids[0], out, kStep - 1, {.params = {.greedy = true}}, 0, nullptr); }
    printf("  draft %.3f ms\n", times.draft * 1e3);
}
