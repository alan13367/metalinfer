#include "engine/generate.h"
#include "engine/drafter.h"
#include <algorithm>
#include <climits>

GenResult generate(Model& m, SessionCache& cache, const Tokenizer& tk, const ChatFormat& format, const Prompt& prompt, const GenParams& gp, const GenHooks& on) {
    GenResult res;
    res.prompt = (int)prompt.ids.size();
    if (prompt.ids.empty()) return res;
    double t0 = nowSec();
    const SessionCache::Start st = cache.start(prompt.ids, prompt.marks, on.progress, prompt.images);
    res.cached = st.reused;
    res.fresh = m.position() - st.reused;
    res.prefillSec = nowSec() - t0;
    if (!st.ok) { res.stopped = true; return res; }
    t0 = nowSec();
    StreamDecoder dec(tk);
    const Dice dice{gp.sampling, gp.seed};
    const int V = m.vocab();
    const int maxNew = gp.maxNew > 0 ? gp.maxNew : INT_MAX;
    Drafter drafter(m, prompt.ids, gp.draft, dice);
    auto emit = [&](int tok) {
        res.ids.push_back(tok);
        drafter.emitted(tok);
        std::string piece = dec.push(tok);
        res.text += piece;
        if (on.token && !on.token(tok, piece)) res.stopped = true;
    };
    // Every emitted token is sampled from the model's own logits; drafts only
    // decide how many positions one pass can confirm, never what is emitted.
    int next = sampleToken(m.logits(), V, dice, 0);
    while ((int)res.ids.size() < maxNew) @autoreleasepool {
        if (format.ends(next)) { res.eos = true; break; }
        emit(next);
        const int room = std::min(maxNew - (int)res.ids.size(), m.maxContext() - m.position());
        if (room < 1 || res.stopped) break;
        int ids[Model::kStep] = {next};
        const int k = drafter.propose(ids + 1, std::min(Model::kStep, room) - 1);
        m.step(ids, 1 + k);
        int n = 1;
        next = sampleToken(m.logits(0), V, dice, (int)res.ids.size());
        while (n <= k && next == ids[n] && !format.ends(next) && !res.stopped) {   // a draft can be the end of the reply, too
            emit(next);
            next = sampleToken(m.logits(n++), V, dice, (int)res.ids.size());
        }
        m.commit(n);
        drafter.result(n - 1);
        res.passes++;
        res.drafted += k;
        res.accepted += n - 1;
        res.copied = drafter.repeats.accepted;
        if (res.stopped) break;
    }
    res.decodeSec = nowSec() - t0;
    std::string tail = dec.flush();
    res.text += tail;
    if (on.token && !tail.empty() && !res.stopped) on.token(-1, tail);
    return res;
}
