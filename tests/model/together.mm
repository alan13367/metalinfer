// Passes that several sequences share must give each of them the logits of its
// own single-token passes, with wrong drafts and trees, and also after one of
// them went on alone or read more text, or while another waits inside a picture.
//
//   build/tests/together <model-dir>
#include "cli/session.h"
#include "expect.h"
#include "picture.h"
#include <algorithm>
#include <cmath>
#include <random>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: together <model-dir>\n"); return 2; }
    Options o;
    o.model = argv[1];
    o.context = 16384;
    const std::unique_ptr<Model> model = loadModel(o, true);
    Model& m = *model;
    const int V = m.vocab(), N = 32;
    std::mt19937 rng(5);
    auto random = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };

    struct Talk {
        int context = 0, done = 0;
        std::vector<int> ids;
        std::vector<float> single;
        MBuf start;
        double sum = 0, worst = 0;
        int n = 0;
    } talks[Model::kLanes];
    const int contexts[] = {30, 700, 2030, 2600};   // 2048 is where both models stop seeing everything in the same way
    for (int l = 0; l < Model::kLanes; l++) {
        Talk& t = talks[l];
        t.context = contexts[l];
        std::vector<int> block(200);
        for (int& x : block) x = random(0, 50000);
        for (int i = 0; i < t.context + N + Model::kStep; i++) t.ids.push_back(block[i % 200]);
        m.use(l);
        m.reset();
        m.prefill(t.ids.data(), t.context);
        t.start = Metal::get().allocNow(m.snapBytes());
        m.save(t.start);
        t.single.resize((size_t)N * V);
        for (int i = 0; i < N; i++) {
            m.step(&t.ids[t.context + i], 1);
            std::copy_n(m.logits(), V, &t.single[(size_t)i * V]);
            m.commit(1);
        }
    }
    auto compare = [&](Talk& t, int row, int place) {
        for (int v = 0; v < V; v += 7) {
            const double d = fabs(m.logits(row)[v] - t.single[(size_t)place * V + v]);
            t.sum += d;
            t.worst = std::max(t.worst, d);
        }
        t.n++;
    };
    for (int lanes = 2; lanes <= Model::kLanes; lanes++) {
        for (int l = 0; l < lanes; l++) {
            Talk& t = talks[l];
            m.use(l);
            m.restore(t.start, t.context);
            t.done = t.n = 0;
            t.sum = t.worst = 0;
        }
        for (int pass = 0; ; pass++) {
            std::vector<int> ids[Model::kLanes], after[Model::kLanes], path[Model::kLanes];
            std::vector<Model::Part> parts;
            for (int l = 0; l < lanes; l++) {
                Talk& t = talks[l];
                // Mostly the same widths, for which the next pass is encoded in advance.
                const int most = std::min(Model::kStep, m.widest() / lanes), T = random(0, 3) ? most : random(1, most);
                if (t.done + T > N) continue;
                ids[l] = {t.ids[t.context + t.done]};
                after[l] = path[l] = {0};
                for (int i = 1; i < T; i++) {
                    const bool right = random(0, 2) > 0 && (m.branches() || path[l].back() == i - 1);
                    after[l].push_back(right ? path[l].back() : m.branches() ? random(0, i - 1) : i - 1);
                    ids[l].push_back(right ? t.ids[t.context + t.done + path[l].size()] : random(0, 50000));
                    if (right) path[l].push_back(i);
                }
                parts.push_back({l, ids[l].data(), T, m.branches() ? after[l].data() : nullptr});
            }
            if (parts.size() < 2) break;
            m.stepAll(parts);
            int row = 0;
            for (const Model::Part& p : parts) {
                Talk& t = talks[p.lane];
                for (size_t i = 0; i < path[p.lane].size(); i++) compare(t, row + path[p.lane][i], t.done + (int)i);
                row += p.T;
            }
            for (const Model::Part& p : parts) {
                Talk& t = talks[p.lane];
                m.use(p.lane);
                m.commit((int)path[p.lane].size(), m.branches() ? path[p.lane].data() : nullptr);
                t.done += (int)path[p.lane].size();
                EXPECT_EQ(m.position() == t.context + t.done && std::equal(m.history().begin(), m.history().end(), t.ids.begin()), true);
            }
            // One of them alone in between: a draft, a pass, or a few tokens to read.
            Talk& t = talks[pass % lanes];
            if (t.done + 3 > N) continue;
            m.use(pass % lanes);
            int drafts[Model::kStep], where[Model::kStep];
            const int next = t.ids[t.context + t.done];
            m.draft(next, drafts, 3, {.params = {.greedy = true}}, 0, m.branches() ? where : nullptr);
            if (pass % 3 == 0) {
                m.step(&next, 1);
                compare(t, 0, t.done);
                m.commit(1);
                t.done++;
            } else if (pass % 3 == 1) {
                m.prefill(&t.ids[t.context + t.done], 3);
                t.done += 3;
                compare(t, 0, t.done - 1);
            }
        }
        for (int l = 0; l < lanes; l++) {
            const Talk& t = talks[l];
            const double mean = t.sum / t.n / (V / 7);
            printf("%d together, context %4d: %2d tokens, mean difference %.4f, worst %.2f\n", lanes, t.context, t.n, mean, t.worst);
            EXPECT_EQ(mean < 0.15, true);
        }
    }
    for (int lanes = 1; m.costs().token == 0 && lanes <= Model::kLanes; lanes++) {   // Shared runs of a draft model, against one for each.
        const Dice greedy{.params = {.greedy = true}};
        int out[2][Model::kLanes][Model::kStep], after[2][Model::kLanes][Model::kStep], same = 0, all = 0;
        double chance[2][Model::kLanes][Model::kStep], worst = 0;
        std::vector<Drafting> one, shared;
        for (int l = 0; l < lanes; l++) {
            m.use(l);
            m.restore(talks[l].start, talks[l].context);
            for (int k = 0; k < 2; k++)
                (k ? shared : one).push_back({l, talks[l].ids[talks[l].context], Model::kStep - 1, &greedy, 0, out[k][l],
                                              m.branches() ? after[k][l] : nullptr, chance[k][l]});
        }
        std::vector<Drafting*> together;
        for (int l = 0; l < lanes; l++) {
            m.draftAll({&one[l]});
            together.push_back(&shared[l]);
        }
        m.draftAll(together);
        for (int l = 0; l < lanes; l++) {
            EXPECT_EQ(one[l].got > 0 && shared[l].got > 0, true);
            if (m.branches()) continue;   // a tree has fewer places when it shares, so it is another one
            for (int i = 0; i < std::min(one[l].got, shared[l].got) && out[0][l][i] == out[1][l][i]; i++, same++)
                worst = std::max(worst, fabs(chance[0][l][i] - chance[1][l][i]));
            all += std::min(one[l].got, shared[l].got);
        }
        printf("drafts for %d: %d of %d as in runs of their own, chances differ by up to %.3f\n", lanes, same, all, worst);
        EXPECT_EQ(same * 10 >= all * 8 && worst < 0.1, true);
    }
    if (m.sees()) {   // The lane in use has stopped in the middle of a picture, and is not in the pass.
        for (int l = 0; l < 2; l++) {
            Talk& t = talks[l];
            m.use(l);
            m.restore(t.start, t.context);
            t.done = t.n = 0;
            t.sum = t.worst = 0;
        }
        const TextSide ts(o);
        const auto picture = Image::open(testPicture(32, 32, 1), Image::kAuto, ts.format->pictures());
        std::vector<int> ids(50, 100);
        ids.insert(ids.end(), picture->tokens(), ts.format->placeholder());
        ids.insert(ids.end(), 50, 100);
        PrefillHooks stop;
        stop.marks = {60, 70};   // where chunks of Qwen4 end; those of Glimmer have 512 tokens
        stop.progress = [](int at) { return at == 0; };
        m.use(2);
        m.reset();
        EXPECT_EQ(m.prefill(ids.data(), (int)ids.size(), &stop, {{50, picture}}), false);
        EXPECT_EQ(m.position() > 50 && m.position() < 50 + picture->tokens(), true);
        for (int pass = 0; pass < 3; pass++) {   // the later ones are encoded in advance
            std::vector<Model::Part> parts;
            for (int l = 0; l < 2; l++) parts.push_back({l, &talks[l].ids[talks[l].context + talks[l].done], 4, nullptr});
            m.use(2);
            m.stepAll(parts);
            for (int i = 0; i < 8; i++) compare(talks[i / 4], i, talks[i / 4].done + i % 4);
            for (int l = 0; l < 2; l++) {
                m.use(l);
                m.commit(4);
                talks[l].done += 4;
            }
        }
        for (int l = 0; l < 2; l++) {
            const double mean = talks[l].sum / talks[l].n / (V / 7);
            printf("next to a picture, context %4d: mean difference %.4f, worst %.2f\n", talks[l].context, mean, talks[l].worst);
            EXPECT_EQ(mean < 0.15, true);
        }
    }
    return finish("together");
}
