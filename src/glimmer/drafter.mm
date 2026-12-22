#include "glimmer/drafter.h"
#include "base/json.h"
#include "base/simd.h"
#include <algorithm>
#include <cmath>
#include <utility>

using namespace glimmer;

static constexpr int kRank = 256, kCandidates = 16, kDyn = 1664;
static constexpr int kBranches = 4;      // most drafts for what follows one token
static constexpr double kTrust = 0.7;    // the draft model is surer of itself than it should be

void GlimmerDrafter::open(const std::string& dir, int vocab) {
    const Json j = parseJson(readFile(dir + "/config.json")), &d = j["dflash_config"];
    tapLayers = d["target_layer_ids"].asInts();
    mask = d["mask_token_id"].asInt();
    check(j["num_hidden_layers"].asInt() == kLayers && (int)tapLayers.size() == kLayers && j["sliding_window"].asInt() == kWindow + 1 &&
              j["num_key_value_heads"].asInt() == kKV && j["vocab_size"].asInt() == vocab,
          "the kernels do not fit the draft model " + dir);
    ws.open(dir);
    nVocab = vocab;
}

void GlimmerDrafter::allocState(int chunk) {
    auto al = [](size_t bytes) { return MBuf(Metal::get().alloc(bytes)); };
    taps = al((size_t)chunk * kLayers * kHidden * kHalf);
    tapSums = al((size_t)chunk * kLayers * kHidden / 64 * F);
    use(0);
    s.ids = al(kBlock * sizeof(int));
    s.dyn = al((size_t)kBlock * kDyn * F);
    s.in2 = al((size_t)kBlock * kHidden * kHalf);
    s.sums2 = al((size_t)kBlock * kHidden / 64 * F);
    s.logits = al((size_t)kBlock * nVocab * F);
    s.rank = al((size_t)kBlock * kRank * F);
}

void GlimmerDrafter::use(int lane) {
    on = lane;
    for (MBuf* b : {&live[on].ringK, &live[on].ringV}) if (!b->valid()) *b = Metal::get().allocNow((size_t)kLayers * kRing * kVec);
}

void GlimmerDrafter::loadWeights() {
    std::vector<float> kn;
    for (int i = 0; i < kLayers; i++) {
        const std::string p = "layers." + std::to_string(i) + ".", a = p + "self_attn.", m = p + "mlp.";
        Layer& L = w.layers[i];
        L.q = ws.dense(a + "q_proj.weight", kHidden);
        L.k = ws.dense(a + "k_proj.weight", kHidden);
        L.v = ws.dense(a + "v_proj.weight", kHidden);
        L.o = ws.dense(a + "o_proj.weight", kQ);
        L.gate = ws.dense(m + "gate_proj.weight", kHidden);
        L.up = ws.dense(m + "up_proj.weight", kHidden);
        L.down = ws.dense(m + "down_proj.weight", kInter);
        L.attnConv = ws.dense(p + "attention_conv.kernel_projection.weight", kHidden);
        L.mlpConv = ws.dense(p + "mlp_conv.kernel_projection.weight", kHidden);
        L.attnBase = ws.upload(ws.readF32(p + "attention_conv.base_kernel"));
        L.mlpBase = ws.upload(ws.readF32(p + "mlp_conv.base_kernel"));
        L.preAttn = ws.upload(ws.readF32(p + "input_layernorm.weight"));
        L.preMlp = ws.upload(ws.readF32(p + "post_attention_layernorm.weight"));
        L.qn = ws.upload(ws.readF32(a + "q_norm.weight"));
        for (float v : ws.readF32(a + "k_norm.weight")) kn.push_back(v);
    }
    w.kn = ws.upload(kn);
    w.fc = ws.dense("fc.weight", kLayers * kHidden);
    w.hiddenNorm = ws.upload(ws.readF32("hidden_norm.weight"));
    w.norm = ws.upload(ws.readF32("norm.weight"));
    w.hiddenRank = ws.loadRaw("candidate_selector.hidden_projection.weight");
    w.before = ws.loadRaw("candidate_selector.predecessor_codebook");
    w.after = ws.loadRaw("candidate_selector.successor_codebook");
    ws.run();
}

void GlimmerDrafter::loadPipelines() {
    auto p = [](const char* n) { return Metal::get().pipe(n); };
    ps = {p("gl_embed"), p("gl_norm"), p("gl_act"), p("df_context"), p("df_prep"), p("df_attn"), p("df_before"), p("df_after"), p("df_rank")};
    ops.load();
}

int GlimmerDrafter::tapAfter(int layer) const {
    for (size_t i = 0; i < tapLayers.size(); i++) if (tapLayers[i] == layer) return (int)i;
    return -1;
}

void GlimmerDrafter::encodeContext(Cmd& c, int T, const std::vector<Span>& spans, MBuf fused, MBuf in, MBuf sums, MBuf p, MBuf ropeFreq) {
    ops.run(c, w.fc, taps, tapSums, fused, kHidden, T);
    c.barrier();
    c.run(ps.norm, {fused, fused, w.hiddenNorm, w.hiddenNorm, in, sums}, {0}, T, 4);
    c.barrier();
    constexpr int kv = kKV * kHeadDim, stride = kLayers * 2 * kv;
    for (int i = 0; i < kLayers; i++) {
        ops.run(c, w.layers[i].k, in, sums, p.at((size_t)i * 2 * kv * F), stride, T);
        ops.run(c, w.layers[i].v, in, sums, p.at((size_t)(i * 2 + 1) * kv * F), stride, T);
    }
    c.barrier();
    for (const Span& n : spans)
        c.run(ps.context, {p.at((size_t)n.first * stride * F), ropeFreq, w.kn, live[n.lane].ringK, live[n.lane].ringV}, {n.at, kRing - 1, n.depth}, (size_t)n.T * 10, 4);
}

void GlimmerDrafter::encode(Cmd& c, const Shared& m) {
    constexpr int T = kBlock, kv = kKV * kHeadDim, stride = kQ + 2 * kv;
    c.run(ps.embed, {m.embed.w, m.embed.sb, s.ids, m.x}, {m.embed.bits, 0}, T, 4);
    c.barrier();
    c.run(ps.norm, {m.x, m.x, w.norm, w.layers[0].preAttn, m.in, m.sums}, {0}, T, 4);
    c.barrier();
    // Both halves of a layer are wrapped in a convolution, whose weights depend on
    // the input of the half.
    auto enter = [&](const Dense& conv, MBuf base) {
        ops.run(c, conv, m.in, m.sums, s.dyn, kDyn, T);
        c.barrier();
        c.run(ps.before, {m.in, s.dyn, base, s.in2, s.sums2}, {}, T * 13, 4);
        c.barrier();
    };
    auto leave = [&](MBuf base, MBuf norm, bool mlp) {
        c.barrier();
        c.run(ps.after, {m.x, m.br, s.dyn, base, norm, m.in, m.sums}, {mlp}, T, 4);
        c.barrier();
    };
    for (int i = 0; i < kLayers; i++) {
        const Layer& L = w.layers[i];
        const MBuf k = ringK().at((size_t)i * kRing * kVec), v = ringV().at((size_t)i * kRing * kVec);
        enter(L.attnConv, L.attnBase);
        ops.run(c, L.q, s.in2, s.sums2, m.p, stride, T);
        ops.run(c, L.k, s.in2, s.sums2, m.p.at(kQ * F), stride, T);
        ops.run(c, L.v, s.in2, s.sums2, m.p.at((size_t)(kQ + kv) * F), stride, T);
        c.barrier();
        c.run(ps.prep, {m.p, m.ropeFreq, L.qn, w.kn.at((size_t)i * kHeadDim * F), m.q, k, v}, {m.par, kRing - 1}, T * 10, 4);
        c.barrier();
        c.run(ps.attn, {m.q, k, v, m.p, m.y, m.ySums}, {m.par, kWindow, kRing - 1}, T * kHeads / 8, 4);
        c.barrier();
        ops.run(c, L.o, m.y, m.ySums, m.br, kHidden, T);
        leave(L.attnBase, L.preMlp, false);
        enter(L.mlpConv, L.mlpBase);
        ops.run(c, L.gate, s.in2, s.sums2, m.p, 2 * kInter, T);
        ops.run(c, L.up, s.in2, s.sums2, m.p.at(kInter * F), 2 * kInter, T);
        c.barrier();
        c.run(ps.act, {m.p, m.act, m.actSums}, {}, T * 39, 4);
        c.barrier();
        ops.run(c, L.down, m.act, m.actSums, m.br, kHidden, T);
        leave(L.mlpBase, i + 1 < kLayers ? w.layers[i + 1].preAttn : w.norm, true);
    }
    ops.run(c, m.head, m.in, m.sums, s.logits, nVocab, 8);
    c.run(ps.rank, {w.hiddenRank, m.in, s.rank}, {}, kRank, 8);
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

int GlimmerDrafter::grow(int next, int* out, int* after, int k, const Dice& dice, int place) const {
    typedef std::pair<float, int> Candidate;
    Candidate found[kBlock][kCandidates];   // by depth, the first `searched`
    int searched = 1;
    std::vector<Node> open;                 // a heap
    auto row = [](MBuf table, int token, float* to) { bf16ToF32((const uint16_t*)table.host() + (size_t)token * kRank, to, kRank); };
    // Adds the likeliest tokens to follow `n`, which is number `index` in the pass.
    auto follow = [&](const Node& n, int index) {
        const int depth = n.depth + 1;
        if (depth == kBlock) return;
        for (; searched <= depth; searched++)
            largest((const float*)s.logits.host() + (size_t)searched * nVocab, nVocab, kCandidates, found[searched]);
        Candidate top[kCandidates];
        std::copy_n(found[depth], kCandidates, top);
        const float* rank = (const float*)s.rank.host() + depth * kRank;
        float before[kRank], behind[kRank];
        row(w.before, n.token, before);
        for (int r = 0; r < kRank; r++) before[r] *= rank[r];
        for (auto& [score, token] : top) {
            row(w.after, token, behind);
            for (int r = 0; r < kRank; r++) score += before[r] * behind[r];
        }
        std::sort(top, top + kCandidates, std::greater<>());

        double score[kCandidates], sum = 0;
        dice.score(top, kCandidates, place + n.depth, score);
        const double best = *std::max_element(score, score + kCandidates);
        for (double& v : score) sum += v = exp(kTrust * (v - best));
        for (int b = 0; b < (after ? kBranches : 1); b++) {
            const int i = (int)(std::max_element(score, score + kCandidates) - score);
            if (score[i] <= 0) break;
            open.push_back({n.chance * score[i] / sum, top[i].second, index, depth});
            std::push_heap(open.begin(), open.end());
            score[i] = 0;
        }
    };
    follow({1, next, 0, 0}, 0);
    int n = 0;
    while (n < std::min(k, kBlock - 1) && open.size()) {
        std::pop_heap(open.begin(), open.end());
        const Node node = open.back();
        open.pop_back();
        out[n] = node.token;
        if (after) after[n] = node.after;
        follow(node, ++n);
    }
    return n;
}

int GlimmerDrafter::draft(int next, int* out, int* after, int k, const Dice& dice, int place, const Shared& shared) {
    Live& l = live[on];
    auto prepare = [&] {
        l.ahead = Cmd();
        l.ahead.begin();
        encode(l.ahead, shared);
        l.ahead.finish();
        l.ready = true;
    };
    if (!l.ready) prepare();
    int* ids = (int*)s.ids.host();
    std::fill(ids, ids + kBlock, mask);
    ids[0] = next;
    Cmd c = l.ahead;
    const double t0 = nowSec();
    c.commitSignal();
    prepare();
    c.waitSignal(t0 + 0.004);

    return grow(next, out, after, k, dice, place);
}
