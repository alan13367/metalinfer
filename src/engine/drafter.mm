#include "engine/drafter.h"
#include <algorithm>
#include <cmath>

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

int Drafter::propose(int* out, int most) {
    fromHead = fromRepeat = 0;
    if (maxDepth == 0 || most < 1) return 0;
    finder.add(text, (int)text.size() - 1);
    auto available = [&](const RepeatFinder::Match& r) { return r.length ? (int)text.size() - r.next : 0; };

    Plan byHead{costs}, byRepeat{costs};
    byHead.extend(1, byModel.chance(), false, std::min(maxDepth, most));
    const RepeatFinder::Match match = finder.find(text);
    if (match.length) byRepeat.extend(1, repeat[classOf(match.length)].chance(), true, std::min(most, available(match)));
    if (byRepeat.drafts && byRepeat.rate() > byHead.rate()) {
        std::copy_n(&text[match.next], byRepeat.drafts, out);
        fromRepeat = byRepeat.drafts;
        matched = match.length;
        return fromRepeat;
    }

    fromHead = m.draft(text.back(), out, byHead.drafts, dice, (int)text.size() - first);
    if (fromHead < 1) return 0;
    // The drafts may have run into a repetition that carries on after them.
    const size_t size = text.size();
    text.insert(text.end(), out, out + fromHead);
    const RepeatFinder::Match after = finder.find(text);
    if (after.length)
        byHead.extend(std::pow(byModel.chance(), fromHead), repeat[classOf(after.length)].chance(), true, std::min(most, fromHead + available(after)));
    fromRepeat = byHead.drafts - fromHead;
    std::copy_n(text.begin() + after.next, fromRepeat, out + fromHead);
    text.resize(size);
    matched = after.length;
    return fromHead + fromRepeat;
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
