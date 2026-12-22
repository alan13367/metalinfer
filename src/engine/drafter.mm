#include "engine/drafter.h"
#include <algorithm>
#include <cmath>
#include <numeric>

void Drafter::Trust::learn(int ok, int drafted) {
    const double keep = 0.97;
    right = right * keep + ok;
    tries = tries * keep + std::min(ok + 1, drafted);
}

/// What a pass is expected to bring: tokens, and the time they take.
struct Plan {
    const DraftCosts& c;
    double tokens = 1, cost = c.pass;
    int drafts = 0;
    double rate() const { return tokens / cost; }

    /// Adds drafts that are right with chance p each, as long as that raises
    /// the rate. `sure`: the chance that everything before them is right.
    /// `free`: they are repetitions, which nobody has to draft.
    void extend(double sure, double p, bool free, int most) {
        for (; drafts < most; drafts++) {
            sure *= p;
            const double more = c.check + (drafts ? 0 : c.many) + (free ? 0 : drafts ? c.token : c.draft + c.token);
            if (sure / more < rate() && drafts) break;
            tokens += sure;
            cost += more;
        }
    }
};

/// How many of n drafts to check: chance[i] is that of the first i + 1 being right.
static int worth(const DraftCosts& c, const double* chance, int n) {
    double tokens = 1, cost = c.pass + c.draft, best = tokens / cost;
    int keep = 0;
    for (int i = 0; i < n; i++) {
        tokens += chance[i];
        cost += c.check + (i ? 0 : c.many);
        if (tokens / cost > best) best = tokens / cost, keep = i + 1;
    }
    return keep;
}

int Drafter::propose(int* out, int* after, int most, int sharers, Drafting* later, int alone) {
    fromHead = fromRepeat = 0;
    std::iota(after, after + std::max(most, alone), 0);
    if (maxDepth == 0 || most < 1) return 0;
    finder.add(text, (int)text.size() - 1);
    auto available = [&](const RepeatFinder::Match& r) { return r.length ? (int)text.size() - r.next : 0; };

    DraftCosts shared = costs;
    shared.pass /= sharers;
    shared.many /= sharers;
    Plan byHead{shared}, byRepeat{shared};
    byHead.extend(1, byModel.chance(), false, std::min(maxDepth, most));
    const RepeatFinder::Match match = finder.find(text);
    if (match.length) byRepeat.extend(1, repeat[classOf(match.length)].chance(), true, std::min(most, available(match)));
    if (byRepeat.drafts && byRepeat.rate() > byHead.rate()) {
        std::copy_n(&text[match.next], byRepeat.drafts, out);
        fromRepeat = byRepeat.drafts;
        matched = match.length;
        return fromRepeat;
    }

    // A draft model writes a whole block in the time of one token, and says how sure it
    // is of each: then those are kept that are worth checking.
    const bool block = costs.token == 0;
    if (block && sharers > 1 && later && maxDepth > 0) {
        *later = {.next = text.back(), .most = std::min(maxDepth, alone), .dice = &dice, .place = (int)text.size() - first, .out = out, .after = m.branches() ? after : nullptr, .chance = chance};
        return 0;
    }
    std::fill(chance, chance + Model::kStep, 0);
    fromHead = m.draft(text.back(), out, block ? std::min(maxDepth, most) : byHead.drafts, dice, (int)text.size() - first, after, chance);
    if (fromHead < 1) return 0;
    if (block && !m.branches()) return fromHead = worth(costs, chance, fromHead);
    for (int i = 0; i < fromHead; i++) if (after[i] != i) return fromHead;   // a tree, which has no single end
    // The drafts may have run into a repetition that carries on after them.
    const size_t size = text.size();
    text.insert(text.end(), out, out + fromHead);
    const RepeatFinder::Match again = finder.find(text);
    if (again.length)
        byHead.extend(std::pow(byModel.chance(), fromHead), repeat[classOf(again.length)].chance(), true, std::min(most, fromHead + available(again)));
    fromRepeat = byHead.drafts - fromHead;
    std::copy_n(text.begin() + again.next, fromRepeat, out + fromHead);
    text.resize(size);
    matched = again.length;
    return fromHead + fromRepeat;
}

void Drafter::ran(int n) {
    if (!fromRepeat) fromHead = n;
    fromHead = std::min(fromHead, n);
    fromRepeat = std::min(fromRepeat, n - fromHead);
}

void Drafter::result(int right) {
    const int ok = std::min(right, fromHead);
    if (fromHead) byModel.learn(ok, fromHead);
    head.drafted += fromHead;
    head.accepted += ok;
    repeats.drafted += fromRepeat;
    repeats.accepted += right - ok;
    if (fromRepeat && ok == fromHead) repeat[classOf(matched)].learn(right - ok, fromRepeat);
}
