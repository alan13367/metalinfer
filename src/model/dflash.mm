#include "model/dflash.h"
#include "base/json.h"
#include "base/simd.h"
#include <algorithm>
#include <cmath>
#include <utility>

static constexpr int kRank = 256, kCandidates = 16;
static constexpr int kBranches = 4;      // most drafts for what follows one token

void DFlash::open(const std::string& dir, int vocab, const Shape& shape) {
    const Json j = parseJson(readFile(dir + "/config.json")), &d = j["dflash_config"];
    of = shape;
    tapLayers = d["target_layer_ids"].asInts();
    mask = d["mask_token_id"].asInt();
    ropeTheta = j["rope_parameters"]["rope_theta"].asNum();
    check(j["num_hidden_layers"].asInt() == kLayers && (int)tapLayers.size() == kLayers && j["sliding_window"].asInt() == kWindow &&
              j["hidden_size"].asInt() == of.hidden && j["num_key_value_heads"].asInt() == of.kv && j["vocab_size"].asInt() == vocab,
          "the kernels do not fit the draft model " + dir);
    ws.open(dir);
    nVocab = vocab;
}

void DFlash::allocState(int chunk, int ring) {
    auto al = [](size_t bytes) { return MBuf(Metal::get().alloc(bytes)); };
    nRing = ring;
    s.taps = al((size_t)chunk * kLayers * of.hidden * kHalf);
    s.tapSums = al((size_t)chunk * kLayers * of.hidden / 64 * F);
    s.line = al(chunk * sizeof(int));
    for (int i = 0; i < chunk; i++) ((int*)s.line.host())[i] = i;
    use(0);
    const size_t n = of.places;
    s.ids = al(n * sizeof(int));
    s.dyn = al(n * of.hidden / 4 * F);
    s.in2 = al(n * of.hidden * kHalf);
    s.sums2 = al(n * of.hidden / 64 * F);
    s.logits = al(n * columns() * F);
    s.rank = al(n * kRank * F);
}

void DFlash::use(int lane) {
    on = lane;
    for (MBuf* b : {&live[on].ringK, &live[on].ringV}) if (!b->valid()) *b = Metal::get().allocNow(kLayers * nRing * vec());
}

void DFlash::loadWeights() {
    const int hidden = of.hidden;
    std::vector<float> kn;
    for (int i = 0; i < kLayers; i++) {
        const std::string p = "layers." + std::to_string(i) + ".", a = p + "self_attn.", m = p + "mlp.";
        Layer& L = w.layers[i];
        L.q = ws.dense(a + "q_proj.weight", hidden);
        L.k = ws.dense(a + "k_proj.weight", hidden);
        L.v = ws.dense(a + "v_proj.weight", hidden);
        L.o = ws.dense(a + "o_proj.weight", of.heads * kHeadDim);
        L.gate = ws.dense(m + "gate_proj.weight", hidden);
        L.up = ws.dense(m + "up_proj.weight", hidden);
        L.down = ws.dense(m + "down_proj.weight", of.inter);
        L.attnConv = ws.dense(p + "attention_conv.kernel_projection.weight", hidden);
        L.mlpConv = ws.dense(p + "mlp_conv.kernel_projection.weight", hidden);
        L.attnBase = ws.upload(ws.readF32(p + "attention_conv.base_kernel"));
        L.mlpBase = ws.upload(ws.readF32(p + "mlp_conv.base_kernel"));
        L.preAttn = ws.upload(ws.readF32(p + "input_layernorm.weight"));
        L.preMlp = ws.upload(ws.readF32(p + "post_attention_layernorm.weight"));
        L.qn = ws.upload(ws.readF32(a + "q_norm.weight"));
        for (float v : ws.readF32(a + "k_norm.weight")) kn.push_back(v);
    }
    w.kn = ws.upload(kn);
    w.fc = ws.dense("fc.weight", kLayers * hidden);
    w.hiddenNorm = ws.upload(ws.readF32("hidden_norm.weight"));
    w.norm = ws.upload(ws.readF32("norm.weight"));
    w.hiddenRank = ws.loadRaw("candidate_selector.hidden_projection.weight");
    w.before = ws.loadRaw("candidate_selector.predecessor_codebook");
    w.after = ws.loadRaw("candidate_selector.successor_codebook");
    std::vector<float> f(kHeadDim / 2);
    for (size_t i = 0; i < f.size(); i++) f[i] = (float)pow(ropeTheta, -(double)i / f.size());
    w.ropeFreq = ws.upload(f);
    ws.run();
}

void DFlash::loadPipelines() {
    const std::string hidden = "_" + std::to_string(of.hidden);
    auto p = [&](const char* n) { return Metal::get().pipe(n + hidden); };
    ps = {p("norm"), Metal::get().pipe("act_" + std::to_string(of.inter)), p("df_tap"), p("df_context"), p("df_prep"), p("df_attn"),
          p("df_before"), p("df_after"), p("df_rank")};
    ops.load();
}

int DFlash::tapAfter(int layer) const {
    for (size_t i = 0; i < tapLayers.size(); i++) if (tapLayers[i] == layer) return (int)i;
    return -1;
}

void DFlash::encodeTap(Cmd& c, MBuf x, int slot, int first, int T) const {
    const size_t at = (size_t)first * kLayers * of.hidden;
    c.run(ps.tap, {x, s.taps.at(at * kHalf), s.tapSums.at(at / 64 * F)}, {slot}, (size_t)T * of.hidden / 512, 4);
}

void DFlash::encodeContext(Cmd& c, int T, const std::vector<Span>& spans, MBuf fused, MBuf in, MBuf sums, MBuf p) const {
    ops.run(c, w.fc, s.taps, s.tapSums, fused, of.hidden, T);
    c.barrier();
    c.run(ps.norm, {fused, fused, w.hiddenNorm, w.hiddenNorm, in, sums}, {0}, T, 4);
    c.barrier();
    const int kv = of.kv * kHeadDim, stride = kLayers * 2 * kv;
    for (int i = 0; i < kLayers; i++) {
        ops.run(c, w.layers[i].k, in, sums, p.at((size_t)i * 2 * kv * F), stride, T);
        ops.run(c, w.layers[i].v, in, sums, p.at((size_t)(i * 2 + 1) * kv * F), stride, T);
    }
    c.barrier();
    for (const Span& n : spans)
        c.run(ps.context, {p.at((size_t)n.first * stride * F), w.ropeFreq, w.kn, live[n.lane].ringK, live[n.lane].ringV}, {n.at, nRing - 1, n.depth},
              (size_t)n.T * kLayers * of.kv / 2, 2);
}

void DFlash::encode(Cmd& c, const std::vector<int>& lanes, const std::vector<MBuf>& par, const Shared& m) {
    const int rows = rowsOf((int)lanes.size()), T = std::max(kBlock, rows * (int)lanes.size());
    int starts = 0;
    for (int t = 0; t < T; t += rows) starts |= int(1u << t);
    const int hidden = of.hidden, heads = of.heads * kHeadDim, kv = of.kv * kHeadDim, stride = heads + 2 * kv, dyn = hidden / 4;
    m.embed(c, s.ids, m.x, T);
    c.barrier();
    c.run(ps.norm, {m.x, m.x, w.norm, w.layers[0].preAttn, m.in, m.sums}, {0}, T, 4);
    c.barrier();
    // Both halves of a layer are wrapped in a convolution, whose weights depend on
    // the input of the half.
    auto enter = [&](const Dense& conv, MBuf base) {
        ops.run(c, conv, m.in, m.sums, s.dyn, dyn, T);
        c.barrier();
        c.run(ps.before, {m.in, s.dyn, base, s.in2, s.sums2}, {starts}, T * hidden / 512, 4);
        c.barrier();
    };
    auto leave = [&](MBuf base, MBuf norm, bool mlp) {
        c.barrier();
        c.run(ps.after, {m.x, m.br, s.dyn, base, norm, m.in, m.sums}, {mlp, starts}, T, 4);
        c.barrier();
    };
    for (int i = 0; i < kLayers; i++) {
        const Layer& L = w.layers[i];
        // For each lane, with the tile of kBlock rows that has its own, and where they are in it.
        auto each = [&](auto f) {
            const size_t ring = (size_t)i * nRing * vec();
            for (size_t n = 0; n < lanes.size(); n++) {
                const int at = (int)n * rows;
                f(live[lanes[n]].ringK.at(ring), live[lanes[n]].ringV.at(ring), par[n], (size_t)(at / kBlock * kBlock), at % kBlock);
            }
        };
        enter(L.attnConv, L.attnBase);
        ops.run(c, L.q, s.in2, s.sums2, m.p, stride, T);
        ops.run(c, L.k, s.in2, s.sums2, m.p.at(heads * F), stride, T);
        ops.run(c, L.v, s.in2, s.sums2, m.p.at((size_t)(heads + kv) * F), stride, T);
        c.barrier();
        each([&](MBuf k, MBuf v, MBuf at, size_t tile, int first) {
            c.run(ps.prep, {m.p.at(tile * stride * F), w.ropeFreq, L.qn, w.kn.at((size_t)i * kHeadDim * F), m.q.at(tile * heads * kHalf), k, v},
                  {at, nRing - 1, first, rows}, kBlock * (of.heads + of.kv) / 4, 4);
        });
        c.barrier();
        each([&](MBuf k, MBuf v, MBuf at, size_t tile, int first) {
            c.run(ps.attn, {m.q.at(tile * heads * kHalf), k, v, m.p, m.y.at(tile * heads * kHalf), m.ySums.at(tile * heads / 64 * F)},
                  {at, kWindow - 1, nRing - 1, first, rows}, kBlock * of.heads / 8, 4);
        });
        c.barrier();
        ops.run(c, L.o, m.y, m.ySums, m.br, hidden, T);
        leave(L.attnBase, L.preMlp, false);
        enter(L.mlpConv, L.mlpBase);
        ops.run(c, L.gate, s.in2, s.sums2, m.p, 2 * of.inter, T);
        ops.run(c, L.up, s.in2, s.sums2, m.p.at(of.inter * F), 2 * of.inter, T);
        c.barrier();
        c.run(ps.act, {m.p, m.act, m.actSums}, {}, T * of.inter / 512, 4);
        c.barrier();
        ops.run(c, L.down, m.act, m.actSums, m.br, hidden, T);
        leave(L.mlpBase, i + 1 < kLayers ? w.layers[i + 1].preAttn : w.norm, true);
    }
    m.head(c, m.in, m.sums, s.logits, T);
    c.run(ps.rank, {w.hiddenRank, m.in, s.rank}, {}, (size_t)kRank * T / 8, 8);
}

/// The n largest of V values, V a multiple of 64.
static void largest(const float* v, int V, int n, std::pair<float, int>* top) {
    auto more = [](auto& a, auto& b) { return a.first > b.first; };
    for (int i = 0; i < n; i++) top[i] = {-INFINITY, 0};
    for (int i = 0; i < V; i += 64) {
        if (blockMax(v + i, 64) <= top[0].first) continue;
        for (int j = i; j < i + 64; j++) {
            if (v[j] <= top[0].first) continue;
            std::pop_heap(top, top + n, more);
            top[n - 1] = {v[j], j};
            std::push_heap(top, top + n, more);
        }
    }
}

/// A token that may join the tree. chance: that the reply gets there, as the draft
/// model sees it; after: index in the pass of the token before it; depth: places
/// after the first token of the pass.
struct Node {
    double chance;
    int token, after, depth;
    bool operator<(const Node& o) const { return chance < o.chance; }
};

int DFlash::grow(const Drafting& d, int first, int rows) const {
    typedef std::pair<float, int> Candidate;
    Candidate found[kBlock][kCandidates];   // by depth, the first `searched`
    int searched = 1;
    std::vector<Node> open;                 // a heap
    auto row = [](MBuf table, int token, float* to) { bf16ToF32((const uint16_t*)table.host() + (size_t)token * kRank, to, kRank); };
    // Adds the likeliest tokens to follow `n`, which is number `index` in the pass.
    auto follow = [&](const Node& n, int index) {
        const int depth = n.depth + 1;
        if (depth == rows) return;
        for (; searched <= depth; searched++)
            largest((const float*)s.logits.host() + (size_t)(first + searched) * columns(), columns(), kCandidates, found[searched]);
        Candidate top[kCandidates];
        std::copy_n(found[depth], kCandidates, top);
        if (of.common) for (auto& c : top) if (c.second >= of.common) c.second += nVocab - columns();
        const float* rank = (const float*)s.rank.host() + (first + depth) * kRank;
        float before[kRank], behind[kRank];
        row(w.before, n.token, before);
        for (int r = 0; r < kRank; r++) before[r] *= rank[r];
        for (auto& [score, token] : top) {
            row(w.after, token, behind);
            for (int r = 0; r < kRank; r++) score += before[r] * behind[r];
        }
        std::sort(top, top + kCandidates, std::greater<>());

        double score[kCandidates], sum = 0;
        d.dice->score(top, kCandidates, d.place + n.depth, score);
        const double best = *std::max_element(score, score + kCandidates);
        for (double& v : score) sum += v = exp(of.trust * (v - best));
        for (int b = 0; b < (d.after ? kBranches : 1); b++) {
            const int i = (int)(std::max_element(score, score + kCandidates) - score);
            if (score[i] <= 0) break;
            open.push_back({n.chance * score[i] / sum, top[i].second, index, depth});
            std::push_heap(open.begin(), open.end());
            score[i] = 0;
        }
    };
    follow({1, d.next, 0, 0}, 0);
    int n = 0;
    while (n < d.most && open.size()) {
        std::pop_heap(open.begin(), open.end());
        const Node node = open.back();
        open.pop_back();
        d.out[n] = node.token;
        if (d.after) d.after[n] = node.after;
        if (d.chance) d.chance[n] = node.chance;
        follow(node, ++n);
    }
    return n;
}

void DFlash::draft(const std::vector<Drafting*>& all, const std::vector<MBuf>& par, const Shared& shared) {
    check(all.size() && all.size() <= Model::kLanes && par.size() == all.size(), "bad number of drafts");
    std::vector<int> lanes;
    for (const Drafting* d : all) lanes.push_back(d->lane);
    const int rows = rowsOf((int)all.size());
    auto prepare = [&] {
        drop();
        Cmd c;
        c.begin();
        encode(c, lanes, par, shared);
        c.finish();
        ahead = c;
        aheadOf = lanes;
    };
    if (aheadOf != lanes) prepare();
    int* ids = (int*)s.ids.host();
    std::fill(ids, ids + of.places, mask);
    for (size_t i = 0; i < all.size(); i++) ids[i * rows] = all[i]->next;
    Cmd c = ahead;
    const double t0 = nowSec();
    c.commitSignal();
    prepare();
    // Timers fire late: back off after waking too late, creep up otherwise.
    const bool early = c.waitSignal(t0 + nap);
    const double dt = nowSec() - t0;
    nap = early ? std::min(nap + dt * 0.01, dt * 0.7) : nap * 0.7;
    for (size_t i = 0; i < all.size(); i++) all[i]->got = grow(*all[i], (int)i * rows, rows);
}
