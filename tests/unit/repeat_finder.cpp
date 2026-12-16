#include "engine/repeat_finder.h"
#include "expect.h"
#include <random>

int main() {
    typedef std::vector<int> Ids;
    RepeatFinder f;
    Ids t = {1, 2, 3, 4, 5, 6, 9, 9, 2, 3, 4};
    f.add(t, (int)t.size() - 1);
    auto m = f.find(t);
    EXPECT_EQ(m.length, 3);
    EXPECT_EQ(t[m.next], 5);
    t.push_back(7);   // never followed 2 3 4
    EXPECT_EQ(f.find(t).length, 0);

    // The longest match wins over a later, shorter one.
    RepeatFinder g;
    t = {1, 2, 3, 4, 50, 8, 2, 3, 4, 60, 1, 2, 3, 4};
    g.add(t, (int)t.size() - 1);
    EXPECT_EQ(t[g.find(t).next], 50);
    EXPECT_EQ(RepeatFinder().find({1, 2, 3, 4}).length, 0);
    EXPECT_EQ(g.find({1, 2}).length, 0);

    // Whatever it finds is a real match, also when the text grows bit by bit.
    std::mt19937 rng(1);
    RepeatFinder h;
    t.clear();
    int found = 0, wrong = 0;
    for (int i = 0; i < 20000; i++) {
        t.push_back(rng() % 12);
        h.add(t, (int)t.size() - 1);
        m = h.find(t);
        if (!m.length) continue;
        found++;
        if (m.next >= (int)t.size()) wrong++;
        for (int k = 0; k < m.length; k++) wrong += t[m.next - 1 - k] != t[t.size() - 1 - k];
    }
    EXPECT_EQ(wrong, 0);
    EXPECT_EQ(found > 10000, true);
    return finish("repeat_finder");
}
