// The MTP head, which drafts tokens for speculative decoding.
#include "model/model.h"
#include "model/internal.h"
#include "base/simd.h"

/// Runs the head on T (hidden stream, following token) pairs whose hidden
/// states sit at position `at` onwards. Leaves its own streams in s.x.
void Model::encodeMtp(Cmd& c, MBuf hidden, int T, int at, bool logits) {
    const int li = cfg.nLayers;
    c.run(pRms, {hidden, mtp.normH, s.mHn}, {8192}, T, 8);
    c.run(pRms, {s.mE, mtp.normE, s.mEn}, {2048}, T, 8);
    c.barrier();
    if (T <= kStep) {
        for (int t = 0; t < T; t++)   // the 4 streams of a token are one 4-row batch
            encodeMul(c, kProj, mtp.fcH, s.mHn.at((size_t)t * 8192 * F), s.mHp.at((size_t)t * 8192 * F), 4, 2048);
        encodeMul(c, kProj, mtp.fcE, s.mEn, s.mEp, T, 2048);
    } else {
        encodeTiled(c, qmm.proj, mtp.fcH.w, mtp.fcH.sb, s.mHn, s.mHp, 2048, 2048, 2048, T * 4);
        encodeTiled(c, qmm.proj, mtp.fcE.w, mtp.fcE.sb, s.mEn, s.mEp, 2048, 2048, 2048, T);
    }
    c.barrier();
    c.bind(pMtpSum, {s.mHp, s.mEp, s.x}, {});
    c.threads(pMtpSum, 8192, T, 256);
    c.barrier();
    if (T > kStep) encodeChunk(c, li, T, at, false);
    else encodeLayer(c, li, T, at, at + T, false);
    if (!logits) return;
    encodeHC(c, mtp.mixer, T, true);
    encodeMul(c, kHead, lmHead, s.mxd.at((size_t)(T - 1) * 2048 * F), s.mLog, 1, kDraftVocab);
}

int Model::draft(int next, int* out, int k) {
    if (!mtpPending || k < 1) return 0;
    const int n = mtpPending, at = pos - n;
    for (int i = 0; i < n; i++)
        embedding(i + 1 < n ? seq->history[at + i + 1] : next, (float*)s.mE.host() + (size_t)i * 2048);
    for (int d = 0; d < k; d++) {
        Cmd c;
        c.begin();
        if (d == 0) encodeMtp(c, mtpH, n, at, true);
        else {
            embedding(out[d - 1], (float*)s.mE.host());
            encodeMtp(c, d == 1 ? s.x.at((size_t)(n - 1) * 8192 * F) : s.x, 1, pos + d - 1, true);
        }
        const double t0 = nowSec();
        c.commitSignal();
        c.waitSignal(0);
        times.draft += nowSec() - t0;
        out[d] = argmax((const float*)s.mLog.host(), kDraftVocab);
    }
    mtpPending = 0;
    return k;
}

void Model::flushMtp(int next) {
    if (!mtpPending) return;
    const int n = mtpPending, at = pos - n;
    for (int i = 0; i < n; i++)
        embedding(i + 1 < n ? seq->history[at + i + 1] : next, (float*)s.mE.host() + (size_t)i * 2048);
    Cmd c;
    c.begin();
    encodeMtp(c, mtpH, n, at, false);
    c.wait();
    mtpPending = 0;
}
