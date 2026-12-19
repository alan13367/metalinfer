// Speed measurements and accuracy checks for working on the engine.
#include "cli/commands.h"
#include "cli/session.h"
#include "base/file.h"
#include "engine/generate.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

static std::vector<int> parseIds(const std::string& s) {
    std::vector<int> v;
    for (size_t p = 0; p < s.size();) {
        size_t c = std::min(s.find(',', p), s.size());
        if (c > p) v.push_back(atoi(s.substr(p, c - p).c_str()));
        p = c + 1;
    }
    return v;
}

static void topk(const float* v, int n, int k) {
    std::vector<int> idx(n);
    for (int i = 0; i < n; i++) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return v[a] > v[b]; });
    printf("top%d:", k);
    for (int i = 0; i < k; i++) printf(" %d(%.3f)", idx[i], v[idx[i]]);
    printf("\n");
}

int runBench(const Options& o) {
    // bench [passes] [T]: decode passes of T tokens over varying token ids
    const std::unique_ptr<Model> model = loadModel(o, false);
    Model& m = *model;
    const int n = o.intArg(0, 100), T = o.intArg(1, 1);
    auto tok = [](int i) { return (11751 + i * 7919) % 200000; };
    for (int round = 0; round < 3; round++) {
        m.reset();
        m.times = {};
        double t0 = nowSec();
        for (int i = 0; i < n; i++) {
            int ids[Model::kStep];
            for (int t = 0; t < T; t++) ids[t] = tok(i * T + t);
            m.step(ids, T);
            m.commit(T);
        }
        double dt = nowSec() - t0;
        printf("[bench] %d passes x %d tok: %.2f ms/pass (gpu %.2f ms), %.1f tok/s\n", n, T, dt / n * 1e3,
               m.times.gpu / n * 1e3, n * T / dt);
    }
    return 0;
}

int runBenchGen(const Options& o) {
    // benchgen [tokens] [depth...]: real chat generations, greedy and sampled, per draft depth
    const TextSide ts(o);
    const std::unique_ptr<Model> model = loadModel(o, true);
    Model& m = *model;
    const char* prompts[] = {
        "Write a Python function that returns the n-th Fibonacci number, then explain its complexity.",
        "Explain how a transistor works to a curious 12 year old, then give three everyday examples.",
        "Escribe un cuento corto sobre un faro abandonado y una tormenta.",
        "Summarize the causes of the First World War in five bullet points."};
    GenParams gp = genParams(o);
    gp.maxNew = o.intArg(0, 300);
    std::vector<int> depths;
    for (size_t i = 1; i < o.args.size(); i++) depths.push_back(o.intArg(i, 0));
    if (depths.empty()) depths = {gp.draft};
    for (int d : depths) for (bool greedy : {true, false}) {
        gp.draft = d;
        gp.sampling.greedy = greedy;
        double tok = 0, sec = 0;
        m.times = {};
        int passes = 0, acc = 0;
        std::string each;
        for (auto p : prompts) {
            SessionCache cache(m);
            auto g = generate(m, cache, ts.tokenizer, *ts.format, ts.format->render({{"user", p, ""}}, "high"), gp);
            tok += g.ids.size(); sec += g.decodeSec; passes += g.passes; acc += g.accepted;
            each += fmt(" %.0f", g.ids.size() / g.decodeSec);
        }
        printf("[benchgen] draft %d %-7s %6.1f tok/s (%s ) | %.2f tok/pass, %.2f ms/pass: check %.2f (gpu %.2f), draft %.2f ms\n", d,
               greedy ? "greedy" : "sampled", tok / sec, each.c_str() + 1, 1 + (double)acc / passes, sec / passes * 1e3,
               m.times.step / passes * 1e3, m.times.gpu / passes * 1e3, m.times.draft / passes * 1e3);
        fflush(stdout);
    }
    return 0;
}

int runProf(const Options& o) {
    // prof [T] [ctx]
    const std::unique_ptr<Model> model = loadModel(o, false);
    Model& m = *model;
    m.profile(o.intArg(0, 1), o.intArg(1, 0));
    return 0;
}

int runCheck(const Options& o) {
    const std::unique_ptr<Model> model = loadModel(o, false);
    Model& m = *model;
    // Top-10 logits of the two sequences the MLX oracle was dumped for.
    int ids[5] = {760, 6511, 314, 9338, 369};
    m.prefill(ids, 5);
    printf("pre5 logits: ");
    topk(m.logits(), m.vocab(), 10);
    m.reset();
    m.prefill(ids, 1);
    printf("one logits: ");
    topk(m.logits(), m.vocab(), 10);
    return 0;
}

int runLogits(const Options& o) {
    check(o.args.size() >= 1, "usage: logits <ids> [stepwise]");
    const std::unique_ptr<Model> model = loadModel(o, false);
    Model& m = *model;
    // logits <ids-csv> [stepwise]: top-10 logits after the sequence
    auto ids = parseIds(o.args[0]);
    const bool stepwise = o.args.size() > 1 && o.args[1] == "stepwise";
    if (stepwise) for (int id : ids) { m.step(&id, 1); m.commit(1); }
    else m.prefill(ids.data(), (int)ids.size());
    printf("logits top10 prev-token-count=%zu stepwise=%d: ", ids.size(), (int)stepwise);
    topk(m.logits(), m.vocab(), 10);
    return 0;
}

int runForce(const Options& o) {
    check(o.args.size() >= 2, "usage: force <ids-file> <out> [T]");
    const std::unique_ptr<Model> model = loadModel(o, false);
    Model& m = *model;
    // force <ids-file> <out> [T]: line 1 prompt ids, line 2 continuation ids fed
    // T at a time; writes the top-20 logits of every step. With --image, the prompt
    // holds the placeholders.
    std::string data = readFile(o.args[0]);
    size_t nl = data.find('\n');
    auto prompt = parseIds(data.substr(0, nl)), gen = parseIds(data.substr(nl + 1));
    const int T = o.intArg(2, 1);
    std::vector<ImageSpan> images;   // one per --image, at the runs of placeholders in the prompt
    if (o.images.size()) {
        check(m.sees(), "this model cannot see images");
        const TextSide ts(o);
        auto at = prompt.begin();
        for (auto& path : o.images) {
            at = std::find(at, prompt.end(), ts.format->placeholder());
            images.push_back({int(at - prompt.begin()), Image::open(readFile(path), Image::kAuto, ts.format->pictures())});
            check(images.back().end() <= (int)prompt.size(), "the prompt has too few placeholders for " + path);
            at += images.back().image->tokens();
        }
    }
    FILE* f = fopen(o.args[1].c_str(), "w");
    check(f != nullptr, "cannot write " + o.args[1]);
    std::vector<int> idx(m.vocab());
    auto dump = [&](const float* lg) {
        for (int i = 0; i < m.vocab(); i++) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        for (int i = 0; i < 20; i++) fprintf(f, "%d:%.5f%c", idx[i], lg[idx[i]], i == 19 ? '\n' : ' ');
    };
    double t0 = nowSec();
    m.prefill(prompt.data(), (int)prompt.size(), nullptr, images);
    double tp = nowSec() - t0, td = 0;
    printf("[force] prefill host %.3fs\n", m.times.host);
    dump(m.logits());
    size_t done = 0;
    while (done + 1 < gen.size()) {
        int n = (int)std::min<size_t>(T, gen.size() - 1 - done);
        double a = nowSec();
        m.step(&gen[done], n);
        m.commit(n);
        td += nowSec() - a;
        for (int t = 0; t < n; t++) dump(m.logits(t));
        done += n;
    }
    fclose(f);
    printf("[force] prefill %zu tok %.3fs (%.1f tok/s), decode %zu tok %.1f tok/s\n", prompt.size(), tp,
           prompt.size() / tp, done, done / td);
    return 0;
}

int runTokFile(const Options& o) {
    // tokfile <file> [special]: token ids of every line
    check(o.args.size() >= 1, "usage: tokfile <file> [special]");
    Tokenizer tk;
    tk.load(o.model);
    std::string data = readFile(o.args[0]);
    const bool allowSpecial = o.args.size() > 1 && o.args[1] == "special";
    size_t p = 0;
    while (p <= data.size()) {
        size_t nl = data.find('\n', p);
        if (nl == std::string::npos) nl = data.size();
        if (nl > p || p < data.size()) {
            auto ids = tk.encode(data.substr(p, nl - p), allowSpecial);
            for (size_t i = 0; i < ids.size(); i++) printf("%s%d", i ? "," : "", ids[i]);
            printf("\n");
        }
        if (nl >= data.size()) break;
        p = nl + 1;
    }
    return 0;
}
