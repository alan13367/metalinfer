#pragma once
#include "engine/repeat_finder.h"
#include "model/model.h"
#include <vector>

/// Proposes the tokens that the next pass should check, from two sources: the
/// model's MTP head, which costs time per token, and repetitions of the context,
/// which are free but only there at times. Learns during a generation how far
/// each can be trusted and picks what should give the most tokens per second.
class Drafter {
public:
    /// `depth`: most tokens to draft with the MTP head at once; 0 turns all
    /// drafting off.
    Drafter(Model& model, const std::vector<int>& prompt, int depth) : m(model), text(prompt), maxDepth(depth) {}

    /// A token was emitted.
    void emitted(int token) { text.push_back(token); }
    /// Drafts up to `most` tokens to follow the last emitted one.
    int propose(int* out, int most);
    /// How many tokens of the last proposal turned out right.
    void result(int right);

    /// Tokens drafted and accepted so far, by source.
    struct Count { int drafted = 0, accepted = 0; } mtp, repeats;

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
    Trust head = {14, 20};

    Model& m;
    std::vector<int> text;
    RepeatFinder finder;
    int maxDepth;
    int fromMtp = 0, fromRepeat = 0, matched = 0;   // the last proposal
};
