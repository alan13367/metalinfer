// The step path: passes of up to kStep tokens of a sequence, used to generate. One token
// runs on dot-product kernels ("_one"), up to kStep on the matrix units ("_multi"). When
// several sequences share a pass it can have more, up to kShared: then the matrices and
// the experts are those of a short chunk of a prompt.
#include "qwen4/qwen4.h"
#include "qwen4/internal.h"
#include <algorithm>
#include <cstring>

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
    if (T > kStep) {
        switch (kind) {
            case kProj: encodeTiled(c, qmm.proj, w.w, w.sb, x, y, rows, 2048, rows, T); break;
            case kHead: encodeTiled(c, qmm.head, w.w, w.sb, x, y, rows, 2048, rows, T); break;
            case kOut: encodeTiled(c, qmm.oproj, w.w, w.sb, x, y, 2048, 4096, 2048, T); break;
            case kDown: encodeTiled(c, qmm.hcDown, w.w, w.sb, x, y, 288, 8192, 288, T); break;
            case kGdnProj: die("no kernel for so many tokens");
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
    else for (int t = 0; t < T; t += 16) {
        const bool few = T - t <= kStep;
        c.run(few ? multi.hcUp : sharedUp, {h.up.w, h.up.sb, s.dn.at((size_t)t * 288 * F), s.nrm.at((size_t)t * 8192 * F), s.mxd.at((size_t)t * 2048 * F)},
              {std::min(16, T - t)}, 2048 / 4 / 4, 4);
    }
    c.barrier();
}

/// Mixture of experts: s.mxd to the branch output s.br.
void Qwen4::encodeMoe(Cmd& c, int li, int T) {
    const MoeW& m = layers[li].moe;
    // Few tokens share an expert, so the tiles of 8 tokens of a prompt would be mostly empty.
    auto experts = [&] {
        c.run(multi.glu, {m.glu.w, m.glu.sb, s.mxd, s.act, s.slot}, {}, (size_t)T * 8 * 64, 4);
        if (T > kStep) encodeTiled(c, qmm.sdown, m.sdown.w, m.sdown.sb, s.sact, s.shd, 2048, 512, 2048, T);
        else c.run(sharedDown, {m.sdown.w, m.sdown.sb, s.sact, s.shd}, {T}, 32, 4);
        c.barrier();
        c.run(multi.moeDown, {m.down.w, m.down.sb, s.act, s.xout, s.slot}, {}, (size_t)T * 8 * 32, 4);
        c.barrier();
        c.bind(pf.moeSum, {s.xout, s.inv, s.sc, s.shd, s.sg, s.br}, {});
        c.threads(pf.moeSum, 512, T, 256);
    };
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
    } else if (T > kStep) {
        encodeTiled(c, qmm.router, m.router, m.router, s.mxd, s.rl, 256, 2048, 256, T);
        encodeTiled(c, qmm.sglu, m.sglu.w, m.sglu.sb, s.mxd, s.sg2, 1024, 2048, 1024, T);
        c.barrier();
        c.bind(pf.glu, {s.sg2, s.sact}, {});
        c.threads(pf.glu, (size_t)T * 512, 1, 256);
        c.run(multi.topk, {s.rl, s.slot, s.inv, s.sc}, {T}, 1, T);
        c.barrier();
        experts();
    } else {
        c.run(multi.router, {m.router, m.router, s.mxd, s.rl, s.mxd, s.mxd}, {256, 256, T, 0}, 32, 8);
        c.run(multi.sglu, {m.sglu.w, m.sglu.sb, s.mxd, s.sact}, {T}, 128, 4);
        c.barrier();
        c.run(multi.topk, {s.rl, s.slot, s.inv, s.sc}, {T}, 1, T);
        c.barrier();
        experts();
    }
    c.barrier();
}

/// Attention proper: projections in s.p to gated head outputs in s.gy.
void Qwen4::encodeAttn(Cmd& c, int li, const Span& n, size_t score) {
    const AttnW& a = layers[li].attn;
    const Sequence& q = *seqOf(n.lane);
    const int T = n.T, limit = n.limit;
    const Arg at = n.at;
    const size_t f = n.first;
    const MBuf raw = live[n.lane].idxRaw[li], p = s.p.at(f * 9856 * F), qs = s.q.at(f * 4096 * F), iq = s.iq.at(f * 512 * F), sel = s.sel.at(f * 513 * F);
    const bool batch = T > kStep, sparse = needsSparse(limit);
    c.run(ps.attnPrep, {p, a.qn, a.kn, ropeFreq, qs, q.k[li], q.v[li], q.rotary}, {at}, (size_t)T * 18, 1);
    c.run(ps.idxKeys, {p, a.ikn, ropeFreq, raw, q.pool[li], q.rotary}, {at, T}, (size_t)T / 4 + 1, 1);
    // A long pass overwrites the raw keys that its first block still needs.
    auto keepRaw = [&] { c.run(ps.idxRaw, {p, raw}, {at, T}, (size_t)std::min(T, 16), 1); };
    if (!batch) keepRaw();
    if (sparse) {
        c.run(ps.idxQuery, {p, a.iqn, ropeFreq, iq, q.rotary}, {at}, (size_t)T * 4, 1);
        const MBuf scores = s.score.at(score * F);
        const int nb = (limit / 4 + 31) / 32 * 32, range = batch ? 256 : 32;
        const int sub = batch ? std::min<size_t>(T, kScores / nb / 32 * 32) : T;
        for (int t0 = 0; t0 < T; t0 += sub) {
            const int m = std::min(sub, T - t0);
            c.barrier();
            Pipe kernel = batch ? pf.score : ps.idxScore;
            c.bind(kernel, {iq, q.pool[li], scores}, {t0, m, nb, range});
            c.groups2(kernel, (nb + range - 1) / range, batch ? (m + 31) / 32 : 1, batch ? 4 : (m + 3) / 4);
            c.barrier();
            c.run(ps.idxSelect, {scores, sel}, {at, t0, nb, 513}, m, batch ? 4 : 16);
        }
    }
    c.barrier();
    if (batch) {
        keepRaw();
        c.run(ps.attnBatch, {qs, q.k[li], q.v[li], p, s.gy, sel}, {at, sparse ? 513 : 0}, (size_t)T * 2, 4);
        return;
    }
    c.run(limit > 64 ? ps.attnStep : ps.attnShort, {qs, q.k[li], q.v[li], p, s.gy.at(f * 4096 * F), sel}, {at, sparse ? 513 : 0}, (size_t)T * 16, limit > 64 ? 16 : 4);
}

void Qwen4::encodeGdnStep(Cmd& c, int li, const Span& n) {
    const GdnW& g = layers[li].gdn;
    const Live& l = live[n.lane];
    c.bind(ps.gdnStep, {s.p.at((size_t)n.first * 12352 * F), l.gdnState[li], g.aExp, g.dt, g.normW, s.gy.at((size_t)n.first * 4096 * F), l.gdnReplay[li]}, {n.T, n.replay});
    c.groupsOf(ps.gdnStep, 32, 16);
}

void Qwen4::encodeLayer(Cmd& c, int li, int T, const Spans& spans, bool write) {
    const LayerW& L = layers[li];
    const bool shared = spans.size() > 1;
    if (L.ple.on) {
        // The PLE block reads and updates the full residual.
        encodeMul(c, kProj, L.ple.proj, s.plE, s.plP, T, 10240);
        if (write) c.run(ps.hcNorm, {s.x, s.br, s.dn, L.ahc.norm, s.nrm}, {1}, T * 4, 8);
        c.barrier();
        for (const Span& n : spans)
            c.run(ps.pleGate, {s.plP.at((size_t)n.first * 10240 * F), s.x.at((size_t)n.first * 8192 * F), L.ple.nk, L.ple.nq, L.ple.nc,
                               s.plG.at((size_t)n.first * 8192 * F), live[n.lane].pleRing}, {n.at, kPleRing}, n.T * 4, 8);
        c.barrier();
        for (const Span& n : spans) {
            c.bind(ps.pleAdd, {s.x.at((size_t)n.first * 8192 * F), s.plG.at((size_t)n.first * 8192 * F), live[n.lane].pleRing, L.ple.convW}, {n.at, kPleRing});
            c.threads(ps.pleAdd, 8192, n.T, 256);
        }
        c.barrier();
        write = false;
    }

    encodeHC(c, L.ahc, T, write);
    encodeTap(c, li, 0, T, T);
    if (L.full) {
        encodeMul(c, kProj, L.attn.proj, s.mxd, s.p, T, 9856);
        c.barrier();
        for (size_t i = 0; i < spans.size(); i++) encodeAttn(c, li, spans[i], i * (kScores / kLanes));
        c.barrier();
        encodeMul(c, kOut, L.attn.o, s.gy, s.br, T, 2048);
    } else {
        if (shared) {   // the convolution is about one sequence, so it cannot be part of the product
            encodeMul(c, kProj, L.gdn.proj, s.mxd, s.p, T, 12352);
            c.barrier();
            for (const Span& n : spans) {
                c.bind(ps.gdnConv, {s.p.at((size_t)n.first * 12352 * F), live[n.lane].gdnRing[li], L.gdn.convW}, {n.at, n.T});
                c.threads(ps.gdnConv, 8192, 1, 256);
            }
        } else encodeMul(c, kGdnProj, L.gdn.proj, s.mxd, s.p, T, 12352, live[spans[0].lane].gdnRing[li], L.gdn.convW, spans[0].at);
        c.barrier();
        for (const Span& n : spans) encodeGdnStep(c, li, n);
        c.barrier();
        encodeMul(c, kOut, L.gdn.o, s.gy, s.br, T, 2048);
    }
    c.barrier();
    encodeHC(c, L.mhc, T, true);
    encodeMoe(c, li, T);
}

/// `early`: cuts the pass before the first layer that needs the n-gram rows, so that the
/// GPU can work while they are read.
void Qwen4::encodeStep(Cmd& c, const Inputs& from, int T, const Spans& spans, bool allLogits, bool early) {
    encodeInputs(c, from, T, spans);
    for (int li = 0; li < cfg.nLayers; li++) {
        if (layers[li].ple.on) {
            if (early) c.cut();
            encodeRows(c, from, T);
        }
        encodeLayer(c, li, T, spans, li > 0);
    }
    encodeHC(c, mixer, T, true);
    if (allLogits) encodeMul(c, kHead, lmHead, s.mxd, s.logits, T, cfg.vocab);
    else encodeMul(c, kHead, lmHead, s.mxd.at((size_t)(T - 1) * 2048 * F), s.logits, 1, cfg.vocab);
    if (speculate) for (const Span& n : spans) encodeHidden(c, s.x.at((size_t)n.first * 8192 * F), live[n.lane].hidden, n.at, n.T);
    encodeFlash(c, spans, T);
}

/// Values an already encoded pass reads when it runs: the position, then the
/// GDN updates it has to apply first.
void Qwen4::setPassArgs() {
    int* p = (int*)me().par.host();
    p[0] = pos;
    p[2] = me().replays;
    p[3] = me().replaySlot;
}

/// Applies the pending GDN updates, so that gdnState is the live state.
void Qwen4::encodeSettle(Cmd& c) {
    if (!me().replays) return;
    int* p = (int*)s.settle.host();
    p[0] = me().replays;
    p[1] = me().replaySlot;
    for (int li = 0; li < cfg.nLayers; li++)
        if (!layers[li].full) encodeGdnStep(c, li, {on, 0, 0, 0, 0, s.settle});
    c.barrier();
    me().replays = 0;
}

void Qwen4::take(const int* ids, int T) {
    check(T >= 1 && T <= kStep && pos + T <= maxSeq + kStep, "bad step");
    ensure(pos + 3 * kStep);   // this pass, and the next one with its drafts
    if (speculate && pos + T - me().mtpPos > kHidden) flushMtp(ids[0]);
    seq->cut(pos);
    seq->append(ids, T);
    seq->place(pos, pos + T + kStep);   // and those of the drafts after it
    readIds(me().in, pos, T);
    setPassArgs();
    me().stepT = T;
}

void Qwen4::run(Cmd c, int T, const std::function<void()>& rows, const std::function<void()>& encode) {
    const double t0 = nowSec();
    c.start();
    try {
        rows();
    } catch (...) {
        // Half of the pass has run, so it cannot be used again. The caller drops the sequences.
        [c.parts.back() waitUntilCompleted];
        dropAhead();
        throw;
    }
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
}

void Qwen4::step(const int* ids, int T, const int* after) {
    check(!after, "bad step");
    take(ids, T);
    // Passes are encoded in advance, one per width, while the GPU is busy. Each
    // is good for any position below its limit.
    Ahead& a = me().ahead[T];
    auto encode = [&] {
        a.limit = pos + 128;
        a.cmd = Cmd();
        a.cmd.begin();
        encodeStep(a.cmd, me().in, T, {spanOf(on, 0, T, a.limit)}, true, true);
        a.cmd.finish();
    };
    if (pos + T > a.limit) encode();
    run(a.cmd, T, [&] { readRows(me().in, pos, T); }, encode);
}

void Qwen4::stepAll(const std::vector<Part>& parts) {
    const int was = on;
    int T = 0;
    for (const Part& p : parts) {
        check(!p.after && T + p.T <= kShared, "too many tokens for a shared pass");
        use(p.lane);
        take(p.ids, p.T);
        memcpy((int*)mixed.ids.host() + T, me().in.ids.host(), p.T * sizeof(int));
        T += p.T;
    }
    // Not before: a cache that had to grow has dropped it.
    bool fits = parts.size() == together.parts.size();
    for (size_t i = 0; fits && i < parts.size(); i++)
        fits = parts[i].lane == together.parts[i].lane && parts[i].T == together.parts[i].T && posOf(parts[i].lane) + parts[i].T <= together.limits[i];
    use(was);
    auto encode = [&] {
        Spans spans;
        int first = 0;
        together = {};
        for (const Part& p : parts) {
            together.limits.push_back(posOf(p.lane) + 128);
            spans.push_back(spanOf(p.lane, first, p.T, together.limits.back()));
            together.parts.push_back({p.lane, nullptr, p.T, nullptr});
            first += p.T;
        }
        together.cmd.begin();
        encodeStep(together.cmd, mixed, T, spans, true, true);
        together.cmd.finish();
    };
    if (!fits) encode();
    auto rows = [&] {
        size_t first = 0;
        for (const Part& p : parts) {
            use(p.lane);
            readRows(me().in, pos, p.T);
            memcpy((char*)mixed.rows.host() + first * 16 * 80, me().in.rows.host(), (size_t)p.T * 16 * 80);
            first += p.T;
        }
        use(was);
    };
    run(together.cmd, T, rows, encode);
}

void Qwen4::commit(int accepted, const int* path) {
    check(!path && accepted >= 1 && accepted <= me().stepT, "bad accept count");
    me().replays = accepted;
    me().replaySlot ^= 1;
    pos += accepted;
    seq->cut(pos);
    me().stepT = 0;
}
