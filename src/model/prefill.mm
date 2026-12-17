// The prefill path: chunks of up to kChunk tokens.
#include "model/model.h"
#include "model/internal.h"
#include <algorithm>
#include <future>

void encodeTiled(Cmd& c, const Tiled& p, MBuf w, MBuf sb, MBuf x, MBuf y, int M, int xStride, int yStride, int T) {
    const int tiles = (T + 31) / 32, big = tiles / 4, rest = tiles % 4, cols = (std::min(M, yStride) + 31) / 32;
    if (big) {
        c.bind(p.big, {w, sb, x, y}, {M, xStride, yStride});
        c.groups2(p.big, cols, big, 4);
    }
    if (rest) {
        const size_t t = (size_t)big * 128 * F;
        c.bind(p.rest, {w, sb, x.at(t * xStride), y.at(t * yStride)}, {M, xStride, yStride});
        c.groups2(p.rest, cols, rest, 1);
    }
}

void Model::encodeChunkHC(Cmd& c, const HcW& h, int T, bool write) {
    c.run(ps.hcNorm, {s.x, s.br, s.dn, h.norm, s.nrm}, {write}, (size_t)T * 4, 8);
    c.barrier();
    encodeChunkMix(c, h, T);
}

/// The hyper-connection after its norm.
void Model::encodeChunkMix(Cmd& c, const HcW& h, int T) {
    encodeTiled(c, qmm.wide, h.down.w, h.down.sb, s.nrm, s.dn, 288, 8192, 288, T);
    c.barrier();
    c.bind(pf.hcAct, {s.dn}, {});
    c.threads(pf.hcAct, 288, T, 288);
    c.barrier();
    encodeTiled(c, qmm.up, h.up.w, h.up.sb, s.dn, s.up, 8192, 288, 8192, T);
    c.barrier();
    c.bind(pf.hcMix, {s.up, s.nrm, s.mxd}, {});
    c.threads(pf.hcMix, 2048, T, 256);
    c.barrier();
}

/// The PLE block reads and updates the full residual. `write`: the last block's
/// output has yet to be added to it.
void Model::encodePle(Cmd& c, int li, int T, int at, bool write) {
    const LayerW& L = layers[li];
    encodeTiled(c, qmm.proj, L.ple.proj.w, L.ple.proj.sb, s.plE, s.plP, 10240, 2048, 10240, T);
    if (write) c.run(ps.hcNorm, {s.x, s.br, s.dn, L.ahc.norm, s.nrm}, {1}, (size_t)T * 4, 8);
    c.barrier();
    c.run(ps.pleGate, {s.plP, s.x, L.ple.nk, L.ple.nq, L.ple.nc, s.plG, pleRing}, {at, kPleRing}, (size_t)T * 4, 8);
    c.barrier();
    c.bind(ps.pleAdd, {s.x, s.plG, pleRing, L.ple.convW}, {at, kPleRing});
    c.threads(ps.pleAdd, 8192, T, 256);
    c.barrier();
}

/// Attention between its two matrices: from s.p to s.gy.
void Model::encodeMixer(Cmd& c, int li, int T, int at) {
    const LayerW& L = layers[li];
    if (L.full) encodeAttn(c, li, T, at, at + T);
    else {
        c.bind(pf.conv, {s.p, gdnRing[li], L.gdn.convW, s.qkv}, {at});
        c.threads(pf.conv, 8192, T, 256);
        c.barrier();
        c.bind(pf.ring, {s.p, gdnRing[li]}, {at, T});
        c.threads(pf.ring, 8192, 3, 256);
        c.run(pf.gdn, {s.qkv, s.p, gdnState[li], L.gdn.aExp, L.gdn.dt, s.gy}, {T}, 32, 16);
        c.barrier();
        c.run(pf.gnorm, {s.gy, s.p, L.gdn.normW}, {}, (size_t)T * 8, 4);
    }
    c.barrier();
}

/// The 8 experts of every token, and the gate of the shared one.
void Model::encodeRouting(Cmd& c, int li, int T) {
    const MoeW& m = layers[li].moe;
    c.run(pf.dot, {m.sgate.w, m.sgate.sb, s.mxd, s.sg}, {}, T, 1);
    c.run(one.topk, {s.rl, s.idx, s.sc}, {}, T, 1);
    c.barrier();
    c.bind(pf.sort, {s.idx, s.ord, s.inv, s.task, s.args}, {T});
    [c.enc setThreadgroupMemoryLength:256 * 4 atIndex:0];
    c.groupsOf(pf.sort, 1, 16);
}

/// The experts up to their activations.
void Model::encodeExperts(Cmd& c, int li) {
    const MoeW& m = layers[li].moe;
    c.barrier();
    c.bind(pf.xglu, {m.glu.w, m.glu.sb, s.mxd, s.act, s.ord, s.task}, {});
    c.indirect(pf.xglu, s.args, 4);
    c.barrier();
}

/// The rest of the experts: the block's output, s.br.
void Model::encodeExpertsOut(Cmd& c, int li, int T) {
    const MoeW& m = layers[li].moe;
    c.bind(pf.xdown, {m.down.w, m.down.sb, s.act, s.xout, s.ord, s.task}, {});
    c.indirect(pf.xdown, s.args.at(12), 4);
    c.barrier();
    c.bind(pf.moeSum, {s.xout, s.inv, s.sc, s.shd, s.sg, s.br}, {});
    c.threads(pf.moeSum, 512, T, 256);
    c.barrier();
}

void Model::encodeChunk(Cmd& c, int li, int T, int at, bool write) {
    const LayerW& L = layers[li];
    const QMat &proj = L.full ? L.attn.proj : L.gdn.proj, &out = L.full ? L.attn.o : L.gdn.o;
    if (L.ple.on) {
        encodePle(c, li, T, at, write);
        write = false;
    }
    encodeChunkHC(c, L.ahc, T, write);
    encodeTiled(c, qmm.proj, proj.w, proj.sb, s.mxd, s.p, proj.M, 2048, proj.M, T);
    c.barrier();
    encodeMixer(c, li, T, at);
    encodeTiled(c, qmm.oproj, out.w, out.sb, s.gy, s.br, 2048, 4096, 2048, T);
    c.barrier();
    encodeChunkHC(c, L.mhc, T, true);
    const MoeW& m = L.moe;
    encodeTiled(c, qmm.router, m.router, m.router, s.mxd, s.rl, 256, 2048, 256, T);
    encodeTiled(c, qmm.sglu, m.sglu.w, m.sglu.sb, s.mxd, s.sg2, 1024, 2048, 1024, T);
    c.barrier();
    c.bind(pf.glu, {s.sg2, s.sact}, {});
    c.threads(pf.glu, (size_t)T * 512, 1, 256);
    encodeRouting(c, li, T);
    encodeTiled(c, qmm.sdown, m.sdown.w, m.sdown.sb, s.sact, s.shd, 2048, 512, 2048, T);
    encodeExperts(c, li);
    encodeExpertsOut(c, li, T);
}

bool Model::prefill(const int* ids, int n, const PrefillHooks* hooks, const std::vector<ImageSpan>& images) {
    const int end = pos + n;
    check(n > 0 && end <= maxSeq, "sequence too long");
    // Before anything else changes, because a damaged picture ends it here. The
    // vision tower borrows buffers that hold nothing between two passes.
    for (const ImageSpan& i : images) {
        if (i.end() <= pos || i.at >= end || vision.ready(*i.image)) continue;
        vision.look(*i.image, {s.x, s.nrm, arena});
        if (hooks && hooks->progress && !hooks->progress(pos)) { vision.tidy(); return false; }
    }
    flushMtp(ids[0]);
    ensure(end + 3 * kStep);
    seq->cut(pos);
    seq->append(ids, n, images);
    seq->place(pos, end + kStep);   // and those of the drafts after it

    std::vector<int> ends;   // chunk boundaries
    const int chunk = offload.ready() ? kChunk : kGpuChunk;
    for (int p = pos; p < end; p = ends.back()) {
        // A long prompt starts with a smaller chunk: nothing runs while its inputs are read.
        int e = std::min(p + (p == pos && n > chunk ? kGpuChunk : chunk), end);
        if (hooks) for (int m : hooks->marks) if (m > p && m < e) e = m;
        ends.push_back(e);
    }
    // One chunk runs on the GPU, the next is queued behind it, and the inputs
    // of the one after that are being read.
    Cmd running;
    id<MTLCommandBuffer> newest = nil;
    bool busy = false, ok = true;
    auto finish = [&] {
        running.wait();
        check(!offload.failed(), "the Neural Engine failed, try again: the GPU works alone from now on");
    };
    std::future<void> reading;
    auto start = [&](size_t i, int first) {
        if (i < ends.size() && ends[i] - first > kStep)
            reading = std::async(std::launch::async, [this, i, first, T = ends[i] - first] { readInputs(in[i % 3], first, T); });
    };
    try {
        start(0, pos);
        for (size_t i = 0; i < ends.size() && ok; i++) {
            const int T = ends[i] - pos;
            const bool last = ends[i] == end;
            // The draft head learns every (hidden, next token) pair known so far;
            // the last hidden state waits for the first sampled token.
            const int pairs = !speculate ? 0 : last ? T - 1 : T;
            Cmd c;
            if (T <= kStep) {
                if (busy) finish();
                busy = false;
                readInputs(in[kStepInputs], pos, T);
                setPassArgs();
                c.begin();
                encodeStep(c, T, pos + T, false);
                c.barrier();
                replays = T;
                replaySlot ^= 1;
                encodeSettle(c);
                start(i + 1, ends[i]);
            } else {
                reading.get();
                start(i + 1, ends[i]);
                c.begin();
                encodeSettle(c);
                encodeInputs(c, in[i % 3], T);
                const bool share = T >= kMinShared && offload.ready();
                if (share) encodeShared(c, T);
                else for (int li = 0; li < cfg.nLayers; li++) {
                    encodeChunk(c, li, T, pos, li > 0);
                    if (li % 8 == 7) c.split();   // let the GPU start early
                }
                encodeChunkHC(c, mixer, T, !share);
                if (last) encodeMul(c, kHead, lmHead, s.mxd.at((size_t)(T - 1) * 2048 * F), s.logits, 1, cfg.vocab);
            }
            c.barrier();
            if (speculate && last) {
                encodeHidden(c, s.x.at((size_t)(T - 1) * 8192 * F), pos + T - 1, 1);
                c.barrier();
            }
            if (pairs) encodeMtp(c, s.x, in[T <= kStep ? kStepInputs : i % 3].ids.at(sizeof(int)), pairs, pos, false);
            mtpPos = pos + pairs;
            if (hooks && hooks->snapshot) {
                MBuf blob = hooks->snapshot(ends[i]);
                if (blob.valid()) encodeState(c, blob, ends[i], true);
            }
            c.commit();
            newest = c.cb;
            if (busy) {
                finish();
                if (hooks && hooks->progress) ok = hooks->progress(pos);
            }
            running = c;
            busy = true;
            pos = ends[i];
        }
        if (reading.valid()) reading.get();
        finish();
    } catch (...) {
        // The caller drops the state that the GPU may still write to: the newest
        // chunk, and the one that was being encoded.
        [newest waitUntilCompleted];
        Cmd fence;
        fence.begin();
        fence.commit();
        [fence.cb waitUntilCompleted];
        if (offload.failed()) {
            fprintf(stderr, "[ane] off until the model is loaded again\n");
            offload.stop();
        }
        throw;
    }
    if (pos < end) seq->cut(pos);
    vision.tidy();
    return pos == end;
}
