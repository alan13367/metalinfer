// The fused path: passes of up to kStep tokens, used to generate.
#include "model/model.h"
#include "model/internal.h"
#include <algorithm>

/// Matvec stages whose kernel differs between one token and several.
void Model::encodeMul(Cmd& c, Mul kind, const QMat& w, MBuf x, MBuf y, int T, int rows, MBuf ring, MBuf conv, Arg at) {
    const Pipes& k = pt[T];
    if (T == 1) {
        switch (kind) {
            case kProj: c.run(k.proj, {w.w, w.sb, x, y}, {2048, rows}, rows / 32, 4); break;
            case kHead: c.run(k.head, {w.w, w.sb, x, y}, {2048, rows}, rows / 64, 8); break;
            case kDown: c.run(k.hcDown, {w.w, w.sb, x, y}, {288, 288}, 130, 4); break;
            case kOut: c.run(k.oproj, {w.w, w.sb, x, y}, {2048, 2048}, 256, 2); break;
            case kGdnProj: c.run(k.gdnProj, {w.w, w.sb, x, y, ring, conv}, {at}, rows / 16, 4); break;
        }
        return;
    }
    const int sp = T == 2 ? 2 : 4;
    switch (kind) {
        case kProj: c.run(k.proj, {w.w, w.sb, x, y, x, x}, {rows, rows, 0}, rows / 8, sp); break;
        case kHead: c.run(k.head, {w.w, w.sb, x, y, x, x}, {rows, rows, 0}, rows / 16, sp); break;
        case kDown: c.run(k.hcDown, {w.w, w.sb, x, y, x, x}, {288, 288, 0}, 65, 4 * sp); break;
        case kOut: c.run(k.oproj, {w.w, w.sb, x, y, x, x}, {2048, 2048, 0}, 256, 2 * sp); break;
        case kGdnProj: c.run(k.gdnProj, {w.w, w.sb, x, y, ring, conv}, {rows, rows, at}, rows / 8, sp); break;
    }
}

void Model::encodeHC(Cmd& c, const HcW& h, int T, bool write) {
    const Pipes& k = pt[T];
    c.run(ps.hcNorm, {s.x, s.br, s.dn, h.norm, s.nrm}, {write}, T * 4, 8);
    c.barrier();
    encodeMul(c, kDown, h.down, s.nrm, s.dn, T, 288);
    c.barrier();
    c.run(k.hcUp, {h.up.w, h.up.sb, s.dn, s.nrm, s.mxd}, {}, 2048 / 4 / 4, 4);
    c.barrier();
}

/// Attention proper: projections in s.p to gated head outputs in s.gy. `limit`
/// is the longest context the encoded pass has to handle.
void Model::encodeAttn(Cmd& c, int li, int T, Arg at, int limit) {
    const AttnW& a = layers[li].attn;
    const bool batch = T > kStep, sparse = needsSparse(limit);
    c.run(ps.attnPrep, {s.p, a.qn, a.kn, ropeFreq, s.q, seq->k[li], seq->v[li]}, {at}, (size_t)T * 18, 1);
    c.run(ps.idxKeys, {s.p, a.ikn, ropeFreq, idxRaw[li], seq->pool[li]}, {at, T}, (size_t)std::min(T, 16) + T / 4 + 1, 1);
    if (sparse) {
        c.run(ps.idxQuery, {s.p, a.iqn, ropeFreq, s.iq}, {at}, (size_t)T * 4, 1);
        const int nb = (limit / 4 + 31) / 32 * 32, range = batch ? 256 : 32;
        const int sub = batch ? std::min<size_t>(T, kScores / nb / 32 * 32) : T;
        for (int t0 = 0; t0 < T; t0 += sub) {
            const int n = std::min(sub, T - t0);
            c.barrier();
            Pipe p = batch ? pf.score : ps.idxScore;
            c.bind(p, {s.iq, seq->pool[li], s.score}, {t0, n, nb, range});
            c.groups2(p, (nb + range - 1) / range, batch ? (n + 31) / 32 : 1, batch ? 4 : 1);
            c.barrier();
            c.run(ps.idxSelect, {s.score, s.sel}, {at, t0, nb, 513}, n, batch ? 4 : 16);
        }
    }
    c.barrier();
    Pipe p = batch ? ps.attnBatch : limit > 64 ? ps.attnStep : ps.attnShort;
    c.run(p, {s.q, seq->k[li], seq->v[li], s.p, s.gy, s.sel}, {at, sparse ? 513 : 0}, (size_t)T * (batch ? 4 : 16), batch ? 1 : limit > 64 ? 16 : 4);
}

void Model::encodeLayer(Cmd& c, int li, int T, Arg at, int limit, bool write) {
    const LayerW& L = layers[li];
    const Pipes& k = pt[T];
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
        c.bind(k.gdnStep, {s.p, gdnState[li], L.gdn.aExp, L.gdn.dt, L.gdn.normW, s.gy}, {});
        [c.enc setBuffer:s.par.b offset:s.par.off + 4 atIndex:6];
        c.groupsOf(k.gdnStep, 32, 16);
        c.barrier();
        encodeMul(c, kOut, L.gdn.o, s.gy, s.br, T, 2048);
    }
    c.barrier();

    encodeHC(c, L.mhc, T, true);
    const MoeW& m = L.moe;
    c.run(k.router, {m.router, s.mxd, s.rl}, {}, 32, 4);
    c.run(ps.sglu, {m.sglu.w, m.sglu.sb, s.mxd, s.sact, s.idx}, {}, T * 64, 4);
    c.run(k.one, {m.sgate.w, m.sgate.sb, s.mxd, s.sg}, {2048, 1}, 1, 1);
    c.barrier();
    c.run(ps.topk, {s.rl, s.idx, s.sc}, {}, T, 1);
    c.barrier();
    c.run(ps.glu, {m.glu.w, m.glu.sb, s.mxd, s.act, s.idx}, {}, T * 128, 4);
    c.barrier();
    c.run(ps.moeDown, {m.down.w, m.down.sb, m.sdown.w, m.sdown.sb, s.act, s.sact, s.idx, s.sc, s.sg, s.br}, {}, T * 128, 4);
    c.barrier();
}

void Model::encodeStep(Cmd& c, int T, int limit, bool allLogits) {
    for (int li = 0; li < cfg.nLayers; li++) encodeLayer(c, li, T, s.par, limit, li > 0);
    encodeHC(c, mixer, T, true);
    if (allLogits) encodeMul(c, kHead, lmHead, s.mxd, s.logits, T, cfg.vocab);
    else encodeMul(c, kHead, lmHead, s.mxd.at((size_t)(T - 1) * 2048 * F), s.logits, 1, cfg.vocab);
}

/// Values an already encoded fused pass reads: position, GDN state slot to read,
/// then the slot for the state after each token.
void Model::setPassArgs(int T, bool keepStates) {
    int* p = (int*)s.par.host();
    p[0] = pos;
    p[1] = gdnCur;
    for (int t = 1; t <= T; t++) p[1 + t] = keepStates && T > 1 ? (gdnCur + t) % kSlots : gdnCur;
}

void Model::step(const int* ids, int T) {
    check(T >= 1 && T <= kStep && pos + T <= maxSeq + kStep, "bad step");
    flushMtp(ids[0]);
    ensure(pos + 3 * kStep);   // this pass, and the next one with its drafts
    seq->history.resize(pos);
    seq->history.insert(seq->history.end(), ids, ids + T);
    hostInputs(T);
    setPassArgs(T, true);
    Cmd c = ahead;
    if (aheadT != T || pos + T > aheadLimit) {
        c = Cmd();
        c.begin();
        encodeStep(c, T, pos + T, true);
        c.finish();
    }
    // Encode the next pass while this one runs, betting on the same T.
    const double t0 = nowSec();
    c.commitSignal();
    ahead = Cmd();
    ahead.begin();
    aheadLimit = pos + 2 * kStep;
    encodeStep(ahead, T, aheadLimit, true);
    ahead.finish();
    aheadT = T;
    // Timers fire late by up to a few ms, so the sleep length adapts: back off
    // after waking too late, creep up otherwise.
    const bool early = c.waitSignal(t0 + napSec[T]);
    const double dt = nowSec() - t0;
    napSec[T] = early ? std::min(napSec[T] + dt * 0.01, dt * 0.7) : napSec[T] * 0.7;
    times.step += dt;
    stepT = T;
}

void Model::commit(int accepted) {
    check(accepted >= 1 && accepted <= stepT, "bad accept count");
    if (stepT > 1) gdnCur = (gdnCur + accepted) % kSlots;
    pos += accepted;
    seq->history.resize(pos);
    mtpPending = speculate ? accepted : 0;   // their hidden streams are still in s.x
    mtpH = s.x;
    stepT = 0;
}
