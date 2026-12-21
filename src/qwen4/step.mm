// The step path: passes of up to kStep tokens, used to generate. One token runs
// on dot-product kernels ("_one"), several on the matrix units ("_multi").
#include "qwen4/qwen4.h"
#include "qwen4/internal.h"
#include <algorithm>

void Qwen4::encodeMul(Cmd& c, Mul kind, const QMat& w, MBuf x, MBuf y, int T, int rows, MBuf ring, MBuf conv, Arg at) {
    if (T == 1) {
        switch (kind) {
            case kProj: c.run(one.proj, {w.w, w.sb, x, y}, {2048, rows}, rows / 32, 4); break;
            case kHead: c.run(one.head, {w.w, w.sb, x, y}, {2048, rows}, rows / 64, 8); break;
            case kDown: c.run(one.hcDown, {w.w, w.sb, x, y}, {288, 288}, 130, 4); break;
            case kOut: c.run(one.oproj, {w.w, w.sb, x, y}, {2048, 2048}, 256, 2); break;
            case kGdnProj: c.run(one.gdnProj, {w.w, w.sb, x, y, ring, conv}, {at}, rows / 16, 4); break;
        }
        return;
    }
    switch (kind) {
        case kProj: c.run(multi.proj, {w.w, w.sb, x, y, x, x}, {rows, rows, T, 0}, rows / 16, 8); break;
        case kHead: c.run(multi.head, {w.w, w.sb, x, y, x, x}, {rows, rows, T, 0}, rows / 32, 4); break;
        case kDown: c.run(multi.hcDown, {w.w, w.sb, x, y, x, x}, {288, 288, T, 0}, 17, 32); break;
        case kOut: c.run(multi.oproj, {w.w, w.sb, x, y, x, x}, {2048, 2048, T, 0}, 128, 8); break;
        case kGdnProj: c.run(multi.gdnProj, {w.w, w.sb, x, y, ring, conv}, {rows, rows, T, at}, rows / 16, 8); break;
    }
}

void Qwen4::encodeHC(Cmd& c, const HcW& h, int T, bool write) {
    c.run(ps.hcNorm, {s.x, s.br, s.dn, h.norm, s.nrm}, {write}, T * 4, 8);
    c.barrier();
    encodeMul(c, kDown, h.down, s.nrm, s.dn, T, 288);
    c.barrier();
    if (T == 1) c.run(one.hcUp, {h.up.w, h.up.sb, s.dn, s.nrm, s.mxd}, {}, 2048 / 4 / 4, 4);
    else c.run(multi.hcUp, {h.up.w, h.up.sb, s.dn, s.nrm, s.mxd}, {T}, 2048 / 4 / 4, 4);
    c.barrier();
}

/// Mixture of experts: s.mxd to the branch output s.br.
void Qwen4::encodeMoe(Cmd& c, const MoeW& m, int T) {
    c.run(pf.dot, {m.sgate.w, m.sgate.sb, s.mxd, s.sg}, {}, T, 1);
    if (T == 1) {
        c.run(one.router, {m.router, s.mxd, s.rl}, {}, 32, 4);
        c.run(one.sglu, {m.sglu.w, m.sglu.sb, s.mxd, s.sact, s.idx}, {}, 64, 4);
        c.barrier();
        c.run(one.topk, {s.rl, s.idx, s.sc}, {}, 1, 1);
        c.barrier();
        c.run(one.glu, {m.glu.w, m.glu.sb, s.mxd, s.act, s.idx}, {}, 128, 4);
        c.barrier();
        c.run(one.moeDown, {m.down.w, m.down.sb, m.sdown.w, m.sdown.sb, s.act, s.sact, s.idx, s.sc, s.sg, s.br}, {}, 128, 4);
    } else {
        c.run(multi.router, {m.router, m.router, s.mxd, s.rl, s.mxd, s.mxd}, {256, 256, T, 0}, 32, 8);
        c.run(multi.sglu, {m.sglu.w, m.sglu.sb, s.mxd, s.sact}, {T}, 128, 4);
        c.barrier();
        c.run(multi.topk, {s.rl, s.slot, s.inv, s.sc}, {T}, 1, T);
        c.barrier();
        c.run(multi.glu, {m.glu.w, m.glu.sb, s.mxd, s.act, s.slot}, {}, (size_t)T * 8 * 64, 4);
        c.run(sharedDown, {m.sdown.w, m.sdown.sb, s.sact, s.shd}, {T}, 32, 4);
        c.barrier();
        c.run(multi.moeDown, {m.down.w, m.down.sb, s.act, s.xout, s.slot}, {}, (size_t)T * 8 * 32, 4);
        c.barrier();
        c.bind(pf.moeSum, {s.xout, s.inv, s.sc, s.shd, s.sg, s.br}, {});
        c.threads(pf.moeSum, 512, T, 256);
    }
    c.barrier();
}

/// Attention proper: projections in s.p to gated head outputs in s.gy. `limit`
/// is the longest context the encoded pass has to handle.
void Qwen4::encodeAttn(Cmd& c, int li, int T, Arg at, int limit) {
    const AttnW& a = layers[li].attn;
    const bool batch = T > kStep, sparse = needsSparse(limit);
    c.run(ps.attnPrep, {s.p, a.qn, a.kn, ropeFreq, s.q, seq->k[li], seq->v[li], seq->rotary}, {at}, (size_t)T * 18, 1);
    c.run(ps.idxKeys, {s.p, a.ikn, ropeFreq, idxRaw[li], seq->pool[li], seq->rotary}, {at, T}, (size_t)T / 4 + 1, 1);
    // A long pass overwrites the raw keys that its first block still needs.
    auto keepRaw = [&] { c.run(ps.idxRaw, {s.p, idxRaw[li]}, {at, T}, (size_t)std::min(T, 16), 1); };
    if (!batch) keepRaw();
    if (sparse) {
        c.run(ps.idxQuery, {s.p, a.iqn, ropeFreq, s.iq, seq->rotary}, {at}, (size_t)T * 4, 1);
        const int nb = (limit / 4 + 31) / 32 * 32, range = batch ? 256 : 32;
        const int sub = batch ? std::min<size_t>(T, kScores / nb / 32 * 32) : T;
        for (int t0 = 0; t0 < T; t0 += sub) {
            const int n = std::min(sub, T - t0);
            c.barrier();
            Pipe p = batch ? pf.score : ps.idxScore;
            c.bind(p, {s.iq, seq->pool[li], s.score}, {t0, n, nb, range});
            c.groups2(p, (nb + range - 1) / range, batch ? (n + 31) / 32 : 1, batch ? 4 : (n + 3) / 4);
            c.barrier();
            c.run(ps.idxSelect, {s.score, s.sel}, {at, t0, nb, 513}, n, batch ? 4 : 16);
        }
    }
    c.barrier();
    if (batch) {
        keepRaw();
        c.run(ps.attnBatch, {s.q, seq->k[li], seq->v[li], s.p, s.gy, s.sel}, {at, sparse ? 513 : 0}, (size_t)T * 2, 4);
        return;
    }
    c.run(limit > 64 ? ps.attnStep : ps.attnShort, {s.q, seq->k[li], seq->v[li], s.p, s.gy, s.sel}, {at, sparse ? 513 : 0}, (size_t)T * 16, limit > 64 ? 16 : 4);
}

void Qwen4::encodeGdnStep(Cmd& c, int li, int T, MBuf replay) {
    const GdnW& g = layers[li].gdn;
    c.bind(ps.gdnStep, {s.p, gdnState[li], g.aExp, g.dt, g.normW, s.gy, gdnReplay[li]}, {T, replay});
    c.groupsOf(ps.gdnStep, 32, 16);
}

void Qwen4::encodeLayer(Cmd& c, int li, int T, Arg at, int limit, bool write) {
    const LayerW& L = layers[li];
    if (L.ple.on) {
        // The PLE block reads and updates the full residual.
        encodeMul(c, kProj, L.ple.proj, s.plE, s.plP, T, 10240);
        if (write) c.run(ps.hcNorm, {s.x, s.br, s.dn, L.ahc.norm, s.nrm}, {1}, T * 4, 8);
        c.barrier();
        c.run(ps.pleGate, {s.plP, s.x, L.ple.nk, L.ple.nq, L.ple.nc, s.plG, pleRing}, {at, kPleRing}, T * 4, 8);
        c.barrier();
        c.bind(ps.pleAdd, {s.x, s.plG, pleRing, L.ple.convW}, {at, kPleRing});
        c.threads(ps.pleAdd, 8192, T, 256);
        c.barrier();
        write = false;
    }

    encodeHC(c, L.ahc, T, write);
    if (L.full) {
        encodeMul(c, kProj, L.attn.proj, s.mxd, s.p, T, 9856);
        c.barrier();
        encodeAttn(c, li, T, at, limit);
        c.barrier();
        encodeMul(c, kOut, L.attn.o, s.gy, s.br, T, 2048);
    } else {
        encodeMul(c, kGdnProj, L.gdn.proj, s.mxd, s.p, T, 12352, gdnRing[li], L.gdn.convW, at);
        c.barrier();
        encodeGdnStep(c, li, T, s.par.at(2 * sizeof(int)));
        c.barrier();
        encodeMul(c, kOut, L.gdn.o, s.gy, s.br, T, 2048);
    }
    c.barrier();
    encodeHC(c, L.mhc, T, true);
    encodeMoe(c, L.moe, T);
}

void Qwen4::encodeStep(Cmd& c, int T, int limit, bool allLogits) {
    encodeInputs(c, in[kStepInputs], T);
    for (int li = 0; li < cfg.nLayers; li++) encodeLayer(c, li, T, s.par, limit, li > 0);
    encodeHC(c, mixer, T, true);
    if (allLogits) encodeMul(c, kHead, lmHead, s.mxd, s.logits, T, cfg.vocab);
    else encodeMul(c, kHead, lmHead, s.mxd.at((size_t)(T - 1) * 2048 * F), s.logits, 1, cfg.vocab);
    if (speculate) encodeHidden(c, s.x, s.par, T);
}

/// Values an already encoded pass reads when it runs: the position, then the
/// GDN updates it has to apply first.
void Qwen4::setPassArgs() {
    int* p = (int*)s.par.host();
    p[0] = pos;
    p[2] = replays;
    p[3] = replaySlot;
}

/// Applies the pending GDN updates, so that gdnState is the live state.
void Qwen4::encodeSettle(Cmd& c) {
    if (!replays) return;
    int* p = (int*)s.settle.host();
    p[0] = replays;
    p[1] = replaySlot;
    for (int li = 0; li < cfg.nLayers; li++)
        if (!layers[li].full) encodeGdnStep(c, li, 0, s.settle);
    c.barrier();
    replays = 0;
}

void Qwen4::step(const int* ids, int T, const int* after) {
    check(!after && T >= 1 && T <= kStep && pos + T <= maxSeq + kStep, "bad step");
    ensure(pos + 3 * kStep);   // this pass, and the next one with its drafts
    if (speculate && pos + T - mtpPos > kHidden) flushMtp(ids[0]);
    seq->cut(pos);
    seq->append(ids, T);
    seq->place(pos, pos + T + kStep);   // and those of the drafts after it
    readInputs(in[kStepInputs], pos, T);
    setPassArgs();
    // Passes are encoded in advance, one per width, while the GPU is busy. Each
    // is good for any position below its limit.
    Ahead& a = ahead[T];
    auto encode = [&] {
        a.limit = pos + 128;
        a.cmd = Cmd();
        a.cmd.begin();
        encodeStep(a.cmd, T, a.limit, true);
        a.cmd.finish();
    };
    if (pos + T > a.limit) encode();
    Cmd c = a.cmd;
    const double t0 = nowSec();
    c.commitSignal();
    encode();
    // Timers fire late by up to a few ms, so the sleep length adapts: back off
    // after waking too late, creep up otherwise.
    const bool early = c.waitSignal(t0 + napSec[T]);
    const double dt = nowSec() - t0;
    napSec[T] = early ? std::min(napSec[T] + dt * 0.01, dt * 0.7) : napSec[T] * 0.7;
    times.step += dt;
    if (lastPass.cb) times.gpu += lastPass.gpuSeconds();   // complete by now, unlike this one
    lastPass = c;
    stepT = T;
}

void Qwen4::commit(int accepted, const int* path) {
    check(!path && accepted >= 1 && accepted <= stepT, "bad accept count");
    replays = accepted;
    replaySlot ^= 1;
    pos += accepted;
    seq->cut(pos);
    stepT = 0;
}
