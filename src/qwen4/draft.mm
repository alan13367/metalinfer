// The two sources of drafts for speculative decoding: a draft model, if there is
// one, or else the MTP head of the checkpoint.
//
// The head sees the sequence as pairs (final hidden streams at p, token at p + 1).
// Passes file their hidden streams in a ring; the head catches up with all
// pairs since mtpPos when it is needed.
#include "qwen4/qwen4.h"
#include "qwen4/internal.h"
#include <algorithm>

void Qwen4::encodeTap(Cmd& c, int li, int first, int T, int all) {
    const int slot = flash && li < cfg.nLayers ? drafter.tapAfter(li - 1) : -1, from = std::max(first, flashFirst(all));
    if (slot >= 0 && from < first + T) drafter.encodeTap(c, s.mxd.at((size_t)(from - first) * 2048 * F), slot, from - flashFirst(all), first + T - from);
}

/// Turns what encodeTap() kept of a pass of `all` tokens into the draft model's context.
void Qwen4::encodeFlash(Cmd& c, const Spans& spans, int all) {
    if (!flash) return;
    std::vector<DFlash::Span> own;
    if (all > kStep && spans.size() == 1) {
        const Span& n = spans[0];
        own.push_back({n.lane, 0, all - flashFirst(all), n.at.v + flashFirst(all), drafter.line()});
    } else for (const Span& n : spans) own.push_back({n.lane, n.first, n.T, n.at, drafter.line()});
    drafter.encodeContext(c, all - flashFirst(all), own, s.br, s.nrm, s.dn, s.p);
}

void Qwen4::draftAll(const std::vector<Drafting*>& all) {
    check(flash, "there is no draft model");
    const double t0 = nowSec();
    const int was = on;
    std::vector<MBuf> par;
    for (const Drafting* d : all) {
        check(d->next >= 0 && d->next < embed.M, "token id out of range");
        use(d->lane);
        *(int*)me().par.host() = pos;
        par.push_back(me().par);
    }
    use(was);
    drafter.draft(all, par, drafting);
    times.draft += nowSec() - t0;
}

/// Files the hidden streams of the T tokens at `at`.
void Qwen4::encodeHidden(Cmd& c, MBuf x, MBuf hidden, Arg at, int T) {
    c.bind(pHidden, {x, hidden}, {at, kHidden});
    c.threads(pHidden, 2048, T, 256);
}

/// Runs the head on T pairs whose hidden streams sit at position `at` onwards.
/// `next`: ids of the following tokens. Leaves its own streams in s.x, and with
/// `logits` those of the last pair in s.mLog.
void Qwen4::encodeMtp(Cmd& c, MBuf streams, MBuf next, int T, int at, bool logits) {
    const int li = cfg.nLayers;
    const bool chunk = T > kStep;
    c.bind(pf.embed, {embed.w, embed.sb, next, s.mE}, {1});
    c.threads(pf.embed, 512, T, 256);
    c.run(pRms, {streams, mtp.normH, s.mHn}, {8192}, T, 8);
    c.barrier();
    c.run(pRms, {s.mE, mtp.normE, s.mEn}, {2048}, T, 8);
    c.barrier();
    if (chunk) {
        encodeTiled(c, qmm.proj, mtp.fcH.w, mtp.fcH.sb, s.mHn, s.mHp, 2048, 2048, 2048, T * 4);
        encodeTiled(c, qmm.proj, mtp.fcE.w, mtp.fcE.sb, s.mEn, s.mEp, 2048, 2048, 2048, T);
    } else {
        for (int r = 0; r < T * 4; r += kStep)   // the 4 streams of a token are 4 rows
            encodeMul(c, kProj, mtp.fcH, s.mHn.at((size_t)r * 2048 * F), s.mHp.at((size_t)r * 2048 * F), std::min(kStep, T * 4 - r), 2048);
        encodeMul(c, kProj, mtp.fcE, s.mEn, s.mEp, T, 2048);
    }
    c.barrier();
    c.bind(pMtpSum, {s.mHp, s.mEp, s.x}, {});
    c.threads(pMtpSum, 8192, T, 256);
    c.barrier();
    if (chunk) encodeChunk(c, li, T, at, false);
    else encodeLayer(c, li, T, {{on, 0, T, at, at + T, {}}}, false);
    if (!logits) return;
    if (chunk) encodeChunkHC(c, mtp.mixer, T, true);
    else encodeHC(c, mtp.mixer, T, true);
    encodeMul(c, kHead, lmHead, s.mxd.at((size_t)(T - 1) * 2048 * F), s.mLog, 1, kDraftVocab);
    c.barrier();
}

/// Feeds the head all pairs up to the current position; `next` follows them.
/// Returns how many pairs the last call to encodeMtp() covered.
int Qwen4::encodeCatchUp(Cmd& c, int next, bool logits) {
    int* ids = (int*)s.mIds.host();
    const int first = me().mtpPos;
    for (int p = first; p < pos; p++) ids[p - first] = p + 1 < pos ? seq->history[p + 1] : next;
    int n = 0;
    while (me().mtpPos < pos) {
        const int slot = me().mtpPos & (kHidden - 1);
        n = std::min(pos - me().mtpPos, kHidden - slot);
        encodeMtp(c, me().hidden.at((size_t)slot * 8192 * F), s.mIds.at((size_t)(me().mtpPos - first) * sizeof(int)), n, me().mtpPos,
                  logits && me().mtpPos + n == pos);
        c.barrier();
        me().mtpPos += n;
    }
    return n;
}

int Qwen4::draft(int next, int* out, int k, const Dice& dice, int place, int*, double* chance) {
    if (flash && k > 0) {
        Drafting d{on, next, k, &dice, place, out, nullptr, chance};
        draftAll({&d});
        return d.got;
    }
    if (!speculate || me().mtpPos >= pos || k < 1) return 0;
    const double t0 = nowSec();
    check(next >= 0 && next < embed.M, "token id out of range");
    Cmd c;
    c.begin();
    int last = encodeCatchUp(c, next, true) - 1;
    uint64_t picked[kStep];
    for (int d = 0;; d++) {   // each draft is picked on the GPU and fed to the next one
        const MBuf id = s.mOut.at((size_t)d * sizeof(int));
        c.run(pArgPart, {s.mLog, s.mBest}, {}, kDraftVocab / 4096, 8);
        c.barrier();
        c.run(pArgPick, {s.mBest, id}, {kDraftVocab / 4096}, 1, 1);
        c.barrier();
        if (d + 1 == k) break;
        picked[d] = c.splitSignal();
        encodeMtp(c, s.x.at((size_t)last * 8192 * F), id, 1, pos + d, true);
        last = 0;
    }
    c.commitSignal();
    picked[k - 1] = c.signal;
    // The step that checks the drafts needs their n-gram rows, and the GPU would
    // be idle while they are read. So each token's rows are read here, while the
    // GPU works on the draft after it. Only the last draft's are left to step().
    const std::vector<int>& h = seq->history;
    std::vector<int> tail(h.end() - std::min<size_t>(2, h.size()), h.end());
    tail.push_back(next);
    for (int d = 0; d < k; d++) {
        const Ngram tok = ngramAt(tail, (int)tail.size() - 1);
        readStepRows(&tok, d, 1);
        c.waitSignal(0, picked[d]);
        out[d] = ((const int*)s.mOut.host())[d];
        tail.push_back(out[d]);
    }
    if (c.failed()) c.wait();   // throws
    times.draft += nowSec() - t0;
    return k;
}

void Qwen4::flushMtp(int next) {
    if (!speculate || me().mtpPos >= pos) return;
    Cmd c;
    c.begin();
    encodeCatchUp(c, next, false);
    c.wait();
}
