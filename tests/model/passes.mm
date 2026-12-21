// Passes of every width must give the logits of single-token passes, also after
// taking tokens back or checking a tree, with and without sparse attention.
//
//   build/tests/passes <model-dir>
#include "cli/session.h"
#include "expect.h"
#include <algorithm>
#include <cmath>
#include <random>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: passes <model-dir>\n"); return 2; }
    Options o;
    o.model = argv[1];
    o.context = 16384;
    const std::unique_ptr<Model> model = loadModel(o, true);
    Model& m = *model;
    const int V = m.vocab(), N = 48;
    std::mt19937 rng(5);
    auto random = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
    MBuf start = Metal::get().allocNow(m.snapBytes());

    for (int context : {30, 1000, 2030, 5000}) {   // 2030: crosses into sparse attention
        // A block of text that repeats keeps the distributions from being flat.
        std::vector<int> block(200), ids;
        for (int& x : block) x = random(0, 50000);
        for (int i = 0; i < context + N + Model::kStep; i++) ids.push_back(block[i % 200]);
        m.reset();
        m.prefill(ids.data(), context);
        m.save(start);

        std::vector<float> single((size_t)N * V);
        for (int i = 0; i < N; i++) {
            m.step(&ids[context + i], 1);
            std::copy_n(m.logits(), V, &single[(size_t)i * V]);
            m.commit(1);
        }
        for (int width = 2; width <= Model::kStep; width++) for (bool takeBack : {false, true}) {
            m.restore(start, context);
            double sum = 0, worst = 0;
            int n = 0;
            for (int i = 0; i + width <= N;) {
                std::vector<int> pass(&ids[context + i], &ids[context + i] + width);
                const int keep = takeBack ? random(1, width) : width;
                for (int t = keep; t < width; t++) pass[t] = random(0, 50000);   // wrong drafts
                m.step(pass.data(), width);
                for (int t = 0; t < keep; t++, n++)
                    for (int v = 0; v < V; v += 7) {
                        const double d = fabs(m.logits(t)[v] - single[(size_t)(i + t) * V + v]);
                        sum += d;
                        worst = std::max(worst, d);
                    }
                m.commit(keep);
                i += keep;
            }
            const double mean = sum / n / (V / 7);
            printf("context %4d, width %d%s: mean difference %.4f, worst %.2f\n", context, width, takeBack ? ", taking back" : "             ", mean, worst);
            EXPECT_EQ(mean < 0.15, true);
        }
        // The right tokens among wrong ones that branch off anywhere, also from each other.
        for (int width = 3; m.branches() && width <= Model::kStep; width++) {
            m.restore(start, context);
            double sum = 0, worst = 0;
            int n = 0;
            for (int i = 0; i + width <= N;) {
                std::vector<int> pass = {ids[context + i]}, after = {0}, path = {0};
                for (int t = 1; t < width; t++) {
                    const bool right = random(0, 2) > 0;
                    after.push_back(right ? path.back() : random(0, t - 1));
                    pass.push_back(right ? ids[context + i + path.size()] : random(0, 50000));
                    if (right) path.push_back(t);
                }
                m.step(pass.data(), width, after.data());
                for (size_t t = 0; t < path.size(); t++, n++)
                    for (int v = 0; v < V; v += 7) {
                        const double d = fabs(m.logits(path[t])[v] - single[(size_t)(i + t) * V + v]);
                        sum += d;
                        worst = std::max(worst, d);
                    }
                m.commit((int)path.size(), path.data());
                i += (int)path.size();
                EXPECT_EQ(m.history().size() == size_t(context + i) && std::equal(m.history().begin(), m.history().end(), ids.begin()), true);
            }
            const double mean = sum / n / (V / 7);
            printf("context %4d, width %d, a tree     : mean difference %.4f, worst %.2f\n", context, width, mean, worst);
            EXPECT_EQ(mean < 0.15, true);
        }
    }
    return finish("passes");
}
