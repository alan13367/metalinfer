#pragma once
#include "engine/repeat_finder.h"
#include "model/model.h"
#include <vector>

/// Proposes the tokens that the next pass should check, from two sources: the
/// model's draft head or draft model, which costs time, and repetitions of the context,
/// which are free but only there at times. Learns during a generation how far
/// each can be trusted and picks what should give the most tokens per second.
class Drafter {
public:
    /// `depth`: most tokens to draft with the head at once; 0 turns all
    /// drafting off, and -1 leaves it to the model.
    Drafter(Model& model, const std::vector<int>& prompt, int depth, const Dice& dice)
        : m(model), costs(model.costs()), dice(dice), first((int)prompt.size()), text(prompt), maxDepth(depth < 0 ? costs.depth : depth) {}

    /// A token was emitted.
    void emitted(int token) { text.push_back(token); }
    /// Drafts up to `most` tokens for a pass that begins with the last emitted one.
    /// after[i] is the index in that pass of the token that out[i] follows.
    /// `sharers`: how many requests share the pass. If they are several, a draft model
    /// should draft for all at once: then this returns 0 and fills in `later`, with up to
    /// `alone` tokens, as the others may leave more room.
    int propose(int* out, int* after, int most, int sharers = 1, Drafting* later = nullptr, int alone = 0);
    /// n tokens followed the last emitted one in the pass: fewer than proposed, or those
    /// drafted later.
    void ran(int n);
    /// How many tokens of the last proposal turned out right.
    void result(int right);

    /// Tokens drafted and accepted so far, by source.
    struct Count { int drafted = 0, accepted = 0; } head, repeats;

private:
    /// Chance that the next drafted token is right if the ones before it are.
    struct Trust {
        double right, tries;
        double chance() const { return right / tries; }
        /// The first `ok` of `drafted` tokens were right. Older results fade.
        void learn(int ok, int drafted);
    };
    static constexpr int kClasses = 5;
    static int classOf(int length) { return length < 4 ? 0 : length < 6 ? 1 : length < 10 ? 2 : length < 20 ? 3 : 4; }
    Trust repeat[kClasses] = {{4, 8}, {5, 8}, {6, 8}, {7, 8}, {7.6, 8}};   // by matched length
    Trust byModel = {14, 20};

    Model& m;
    const DraftCosts costs;
    const Dice dice;
    const int first;      // where the reply begins in text
    std::vector<int> text;
    RepeatFinder finder;
    int maxDepth;
    double chance[Model::kStep] = {};   // of the drafts of the last proposal
    int fromHead = 0, fromRepeat = 0, matched = 0;   // the last proposal
};
