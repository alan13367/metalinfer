#include "engine/drafter.h"
#include <algorithm>
#include <cmath>

// Relative costs of a pass that checks n drafts and of drafting one token with
// the MTP head, in units of about a millisecond on an M4 Max.
static double passCost(int drafts) { return drafts ? 11.5 + 1.2 * (1 + drafts) : 11.5; }
static constexpr double kMtpCost = 0.95;

void Drafter::Trust::learn(int ok, int drafted) {
    const double keep = 0.97;
    right = right * keep + ok;
    tries = tries * keep + std::min(ok + 1, drafted);
}

/// What a pass is expected to bring: tokens, and the time they take.
struct Plan {
    double tokens = 1, cost = passCost(0);
    int drafts = 0;
    double rate() const { return tokens / cost; }

    /// Adds drafts that are right with chance p each, as long as that raises
    /// the rate. `sure`: the chance that everything before them is right.
    void extend(double sure, double p, double draftCost, int most) {
        for (; drafts < most; drafts++) {
            sure *= p;
            const double more = passCost(drafts + 1) - passCost(drafts) + draftCost;
            if (sure / more < rate() && drafts) break;
            tokens += sure;
            cost += more;
        }
    }
};

int Drafter::propose(int* out, int most) {
    fromMtp = fromRepeat = 0;
    if (maxDepth < 1 || most < 1) return 0;
    finder.add(text, (int)text.size() - 1);
    auto available = [&](const RepeatFinder::Match& r) { return r.length ? (int)text.size() - r.next : 0; };

    Plan byHead, byRepeat;
    byHead.extend(1, head.chance(), kMtpCost, std::min(maxDepth, most));
    const RepeatFinder::Match match = finder.find(text);
    if (match.length) byRepeat.extend(1, repeat[classOf(match.length)].chance(), 0, std::min(most, available(match)));
    if (byRepeat.drafts && byRepeat.rate() > byHead.rate()) {
        std::copy_n(&text[match.next], byRepeat.drafts, out);
        fromRepeat = byRepeat.drafts;
        matched = match.length;
        return fromRepeat;
    }

    fromMtp = m.draft(text.back(), out, byHead.drafts);
    if (fromMtp < 1) return 0;
    // The drafts may have run into a repetition that carries on after them.
    const size_t size = text.size();
    text.insert(text.end(), out, out + fromMtp);
    const RepeatFinder::Match after = finder.find(text);
    if (after.length)
        byHead.extend(std::pow(head.chance(), fromMtp), repeat[classOf(after.length)].chance(), 0, std::min(most, fromMtp + available(after)));
    fromRepeat = byHead.drafts - fromMtp;
    std::copy_n(text.begin() + after.next, fromRepeat, out + fromMtp);
    text.resize(size);
    matched = after.length;
    return fromMtp + fromRepeat;
}

void Drafter::result(int right) {
    const int ok = std::min(right, fromMtp);
    if (fromMtp) head.learn(ok, fromMtp);
    mtp.drafted += fromMtp;
    mtp.accepted += ok;
    repeats.drafted += fromRepeat;
    repeats.accepted += right - ok;
    if (fromRepeat && ok == fromMtp) repeat[classOf(matched)].learn(right - ok, fromRepeat);
}
