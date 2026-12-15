// The prefill path: chunks of up to kChunk tokens.
#include "model/model.h"
#include "model/internal.h"
#include <algorithm>
#include <future>

void Model::encodeTiled(Cmd& c, const Tiled& p, MBuf w, MBuf sb, MBuf x, MBuf y, int M, int xStride, int yStride, int T) {
    const int tiles = (T + 31) / 32, big = tiles / 4, rest = tiles % 4, cols = yStride < M ? yStride / 32 : M / 32;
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

void Model::encodeChunk(Cmd& c, int li, int T, int at, bool write) {
    const LayerW& L = layers[li];
    if (L.ple.on) {
        encodeTiled(c, qmm.proj, L.ple.proj.w, L.ple.proj.sb, s.plE, s.plP, 10240, 2048, 10240, T);
        if (write) c.run(ps.hcNorm, {s.x, s.br, s.dn, L.ahc.norm, s.nrm}, {1}, (size_t)T * 4, 8);
        c.barrier();
        c.run(ps.pleGate, {s.plP, s.x, L.ple.nk, L.ple.nq, L.ple.nc, s.plG, pleRing}, {at, kPleRing}, (size_t)T * 4, 8);
        c.barrier();
        c.bind(ps.pleAdd, {s.x, s.plG, pleRing, L.ple.convW}, {at, kPleRing});
        c.threads(ps.pleAdd, 8192, T, 256);
        c.barrier();
        write = false;
    }

    encodeChunkHC(c, L.ahc, T, write);
    if (L.full) {
        encodeTiled(c, qmm.proj, L.attn.proj.w, L.attn.proj.sb, s.mxd, s.p, 9856, 2048, 9856, T);
        c.barrier();
        encodeAttn(c, li, T, at, at + T);
        c.barrier();
        encodeTiled(c, qmm.oproj, L.attn.o.w, L.attn.o.sb, s.gy, s.br, 2048, 4096, 2048, T);
    } else {
        encodeTiled(c, qmm.proj, L.gdn.proj.w, L.gdn.proj.sb, s.mxd, s.p, 12352, 2048, 12352, T);
        c.barrier();
        c.bind(pf.conv, {s.p, gdnRing[li], L.gdn.convW, s.qkv}, {at});
        c.threads(pf.conv, 8192, T, 256);
        c.barrier();
        c.bind(pf.ring, {s.p, gdnRing[li]}, {at, T});
        c.threads(pf.ring, 8192, 3, 256);
        c.run(pf.gdn, {s.qkv, s.p, gdnState[li].at(gdnCur * kGdnSlot * F), L.gdn.aExp, L.gdn.dt, s.gy}, {T}, 32, 16);
        c.barrier();
        c.run(pf.gnorm, {s.gy, s.p, L.gdn.normW}, {}, (size_t)T * 8, 4);
        c.barrier();
        encodeTiled(c, qmm.oproj, L.gdn.o.w, L.gdn.o.sb, s.gy, s.br, 2048, 4096, 2048, T);
    }
    c.barrier();

    encodeChunkHC(c, L.mhc, T, true);
    const MoeW& m = L.moe;
    encodeTiled(c, qmm.router, m.router, m.router, s.mxd, s.rl, 256, 2048, 256, T);
    encodeTiled(c, qmm.sglu, m.sglu.w, m.sglu.sb, s.mxd, s.sg2, 1024, 2048, 1024, T);
    c.run(pf.dot, {m.sgate.w, m.sgate.sb, s.mxd, s.sg}, {}, T, 1);
    c.barrier();
    c.run(ps.topk, {s.rl, s.idx, s.sc}, {}, T, 1);
    c.bind(pf.glu, {s.sg2, s.sact}, {});
    c.threads(pf.glu, (size_t)T * 512, 1, 256);
    c.barrier();
    c.bind(pf.sort, {s.idx, s.ord, s.inv, s.task, s.args}, {T});
    [c.enc setThreadgroupMemoryLength:256 * 4 atIndex:0];
    c.groupsOf(pf.sort, 1, 16);
    encodeTiled(c, qmm.sdown, m.sdown.w, m.sdown.sb, s.sact, s.shd, 2048, 512, 2048, T);
    c.barrier();
    c.bind(pf.xglu, {m.glu.w, m.glu.sb, s.mxd, s.act, s.ord, s.task}, {});
    c.indirect(pf.xglu, s.args, 4);
    c.barrier();
    c.bind(pf.xdown, {m.down.w, m.down.sb, s.act, s.xout, s.ord, s.task}, {});
    c.indirect(pf.xdown, s.args.at(12), 4);
    c.barrier();
    c.bind(pf.moeSum, {s.xout, s.inv, s.sc, s.shd, s.sg, s.br}, {});
    c.threads(pf.moeSum, 512, T, 256);
    c.barrier();
}

bool Model::prefill(const int* ids, int n, const PrefillHooks* hooks) {
    const int end = pos + n;
    check(n > 0 && end <= maxSeq, "sequence too long");
    flushMtp(ids[0]);
    ensure(end + 3 * kStep);
    seq->history.resize(pos);
    seq->history.insert(seq->history.end(), ids, ids + n);

    std::vector<int> ends;   // chunk boundaries
    for (int p = pos; p < end; p = ends.back()) {
        int e = std::min(p + kChunk, end);
        if (hooks) for (int m : hooks->marks) if (m > p && m < e) e = m;
        ends.push_back(e);
    }
    // One chunk runs on the GPU, the next is queued behind it, and the inputs
    // of the one after that are being read.
    Cmd running;
    bool busy = false, ok = true;
    std::future<void> reading;
    auto start = [&](size_t i, int first) {
        if (i < ends.size() && ends[i] - first > kStep)
            reading = std::async(std::launch::async, [this, i, first, T = ends[i] - first] { chunkInputs(i % 3, first, T); });
    };
    start(0, pos);
    for (size_t i = 0; i < ends.size() && ok; i++) {
        const int T = ends[i] - pos;
        const bool last = ends[i] == end;
        // The draft head learns every (hidden, next token) pair known so far;
        // the last hidden state waits for the first sampled token.
        const int pairs = !speculate ? 0 : last ? T - 1 : T;
        Cmd c;
        if (T <= kStep) {
            if (busy) running.wait();
            busy = false;
            hostInputs(T);
            for (int t = 0; t < pairs; t++) embedding(seq->history[pos + t + 1], (float*)s.mE.host() + (size_t)t * 2048);
            setPassArgs(T, false);
            c.begin();
            encodeStep(c, T, pos + T, false);
            start(i + 1, ends[i]);
        } else {
            reading.get();
            start(i + 1, ends[i]);
            c.begin();
            c.bind(pf.embed, {embed.w, embed.sb, in[i % 3].ids, s.x}, {4});
            c.threads(pf.embed, 512, T, 256);
            c.bind(pf.rows, {in[i % 3].rows, s.plE}, {});
            c.threads(pf.rows, 32, (size_t)T * 16, 256);
            c.barrier();
            for (int li = 0; li < cfg.nLayers; li++) {
                encodeChunk(c, li, T, pos, li > 0);
                if (li % 8 == 7) c.split();   // let the GPU start early
            }
            encodeChunkHC(c, mixer, T, true);
            if (last) encodeMul(c, kHead, lmHead, s.mxd.at((size_t)(T - 1) * 2048 * F), s.logits, 1, cfg.vocab);
            if (pairs) {
                c.bind(pf.embed, {embed.w, embed.sb, in[i % 3].ids.at(4), s.mE}, {1});
                c.threads(pf.embed, 512, pairs, 256);
            }
        }
        c.barrier();
        if (speculate && last) {
            c.bind(pCopy, {s.x.at((size_t)(T - 1) * 8192 * F), hPrev}, {});
            c.threads(pCopy, 2048, 1, 256);
            c.barrier();
            mtpH = hPrev;
        }
        if (pairs) encodeMtp(c, s.x, pairs, pos, false);
        if (hooks && hooks->snapshot) {
            MBuf blob = hooks->snapshot(ends[i]);
            if (blob.valid()) encodeState(c, blob, ends[i], true);
        }
        c.commit();
        if (busy) {
            running.wait();
            if (hooks && hooks->progress) ok = hooks->progress(pos);
        }
        running = c;
        busy = true;
        pos = ends[i];
        mtpPending = speculate && last ? 1 : 0;
    }
    if (reading.valid()) reading.get();
    running.wait();
    if (pos < end) seq->history.resize(pos);
    return pos == end;
}
