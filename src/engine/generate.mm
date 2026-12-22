#include "engine/generate.h"
#include "engine/drafter.h"
#include <algorithm>
#include <climits>
#include <utility>

static GenResult answer(Model& m, SessionCache& cache, SessionCache::Use& use, const Tokenizer& tk, const ChatFormat& format, const Prompt& prompt,
                        const GenParams& gp, const GenHooks& on) {
    GenResult res;
    res.prompt = (int)prompt.ids.size();
    if (prompt.ids.empty()) return res;
    double t0 = nowSec();
    const SessionCache::Start st = cache.start(prompt.ids, prompt.marks, on.progress, prompt.images, &use);
    res.cached = st.reused;
    res.fresh = m.position() - st.reused;
    res.prefillSec = nowSec() - t0 - std::exchange(use.away, 0);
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
        const int left = std::min(maxNew - (int)res.ids.size(), m.maxContext() - m.position());
        if (left < 1 || res.stopped) break;
        int ids[Model::kStep] = {next}, after[Model::kStep] = {}, path[Model::kStep] = {};
        const auto room = use.room();
        Drafting later;
        int k = drafter.propose(ids + 1, after + 1, std::min(room.tokens, left) - 1, room.sharers, &later, std::min(Model::kStep, left) - 1);
        const int first = use.step(ids, 1 + k, m.branches() ? after : nullptr, later.most ? &later : nullptr);
        if (use.ran && use.ran != 1 + k) drafter.ran(k = use.ran - 1);
        int n = 1;
        for (int at = 0;;) {   // from each right token to the draft after it that is right, too
            next = sampleToken(m.logits(first + at), V, dice, (int)res.ids.size());
            if (format.ends(next) || res.stopped) break;   // a draft can be the end of the reply, too
            int hit = at + 1;
            while (hit <= k && !(after[hit] == at && ids[hit] == next)) hit++;
            if (hit > k) break;
            emit(next);
            path[n++] = at = hit;
        }
        m.commit(n, m.branches() ? path : nullptr);
        drafter.result(n - 1);
        res.passes++;
        res.drafted += k;
        res.accepted += n - 1;
        res.copied = drafter.repeats.accepted;
        if (!use.wanted) res.stopped = true;
        if (res.stopped) break;
    }
    res.decodeSec = nowSec() - t0 - use.away;
    std::string tail = dec.flush();
    res.text += tail;
    if (on.token && !tail.empty() && !res.stopped) on.token(-1, tail);
    return res;
}

GenResult generate(Model& m, SessionCache& cache, const Tokenizer& tk, const ChatFormat& format, const Prompt& prompt, const GenParams& gp, const GenHooks& on) {
    SessionCache::Use use(cache, on.relay);
    try {
        return answer(m, cache, use, tk, format, prompt, gp, on);
    } catch (...) {
        use.drop();
        throw;
    }
}
