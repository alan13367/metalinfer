#pragma once
#include <vector>

/// Finds where a growing text repeats something it already said: a file being
/// rewritten, a name, an earlier answer. What followed last time is a good guess
/// for what follows now.
class RepeatFinder {
public:
    struct Match {
        int next = 0;     // index of the token that followed the earlier occurrence
        int length = 0;   // tokens in common before it, at most kLongest; 0: no match
    };
    static constexpr int kShortest = 3, kLongest = 32;

    /// Indexes text[0, size). Later calls must extend the same text.
    void add(const std::vector<int>& text, int size);
    /// The longest earlier occurrence of the end of `text`, the latest one if
    /// several are equally long. The last tokens need not be indexed.
    Match find(const std::vector<int>& text) const;

private:
    static constexpr int kTries = 32;
    static unsigned slot(const int* last);
    std::vector<int> head, prev;   // chains of positions whose last kShortest tokens hash alike
};
