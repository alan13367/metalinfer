// Reads the checkpoint and prepares everything the passes need.
#include "model/model.h"
#include "model/internal.h"
#include <algorithm>
#include <cmath>

void Model::load(const std::string& dir, const ModelOptions& options) {
    maxSeq = options.maxContext / 4 * 4;   // whole key blocks
    cfg = ModelConfig::load(dir);
    check(cfg.hidden == 2048 && cfg.hcCount == 4 && cfg.hcLowrank == 256 && cfg.nHeads == 16 && cfg.nKVHeads == 2 &&
              cfg.headDim == 256 && cfg.linKHeads == 16 && cfg.linVHeads == 32 && cfg.linKDim == 128 && cfg.linVDim == 128 &&
              cfg.nExperts == 256 && cfg.topK == 8 && cfg.moeInter == 512 && cfg.sharedInter == 512 && cfg.convKernel == 4 &&
              cfg.ngramSize == 3 && cfg.headsPerNgram == 8 && cfg.pleEmbedDim == 2048 && cfg.pleConvKernel == 4 && cfg.rotaryDim == 64,
          "the kernels are specialised for Qwen4-35B-A3B");
    ws.open(dir);
    loadWeights();
    speculate = options.speculate && (int)layers.size() > cfg.nLayers;
    allocState();
    reset();
    loadPipelines();
    Metal::get().wire();
}

void Model::loadWeights() {
    const std::string P = "language_model.model.";
    embed = ws.load(P + "embed_tokens.weight", 2048, 8, 64);
    lmHead = ws.load("language_model.lm_head.weight", 2048, 6, 64);
    check(embed.M == cfg.vocab && lmHead.M == cfg.vocab, "vocab mismatch");
    mixer = loadHc(P + "hyper_connection_mixer.");
    for (int i = 0; i < cfg.nLayers; i++) {
        const std::string prefix = P + "layers." + std::to_string(i) + ".";
        LayerW L;
        L.full = cfg.layerTypes[i] == 1;
        L.ahc = loadHc(prefix + "attn_hyper_connection.");
        L.mhc = loadHc(prefix + "mlp_hyper_connection.");
        L.moe = loadMoe(prefix + "mlp.");
        if (L.full) L.attn = loadAttn(prefix + "self_attn.");
        else L.gdn = loadGdn(prefix + "linear_attn.");
        if (std::count(cfg.pleLayers.begin(), cfg.pleLayers.end(), i)) L.ple = loadPle(prefix + "ple.");
        layers.push_back(L);
    }
    if (ws.has("mtp.fc_hidden.weight")) {
        mtp.mixer = loadHc("mtp.hyper_connection_mixer.");
        mtp.fcE = ws.load("mtp.fc_embedding.weight", 2048, 8, 64);
        mtp.fcH = ws.load("mtp.fc_hidden.weight", 2048, 8, 64);
        mtp.normE = ws.normScale("mtp.pre_fc_norm_embedding.weight");
        mtp.normH = ws.normScale("mtp.pre_fc_norm_hidden.weight");
        LayerW L;
        L.full = true;
        L.ahc = loadHc("mtp.layers.0.attn_hyper_connection.");
        L.mhc = loadHc("mtp.layers.0.mlp_hyper_connection.");
        L.attn = loadAttn("mtp.layers.0.self_attn.");
        L.moe = loadMoe("mtp.layers.0.mlp.");
        layers.push_back(L);
    }
    std::vector<float> f(32);
    for (int i = 0; i < 32; i++) f[i] = powf(cfg.ropeTheta, -(float)i / 32.0f);
    ropeFreq = ws.upload(f);
    ws.run();
}

HcW Model::loadHc(const std::string& prefix) {
    HcW h;
    h.down = ws.matrix(288, 8192, 8, 64);   // 256 mix rows, 4 inject rows (none in the final mixer), padding
    int r = ws.addRows(h.down, prefix + "input_mix_weight_down.weight");
    if (ws.has(prefix + "block_inject_weight.weight")) ws.addRows(h.down, prefix + "block_inject_weight.weight", r);
    h.up = ws.matrix(8192, 256, 8, 64);     // row (stream s, j) -> j*4 + s
    for (int s = 0; s < 4; s++) ws.addRows(h.up, prefix + "input_mix_weight_up.weight", s, 4, s * 2048, 2048);
    h.norm = ws.normScale(prefix + "hc_norm.weight");
    return h;
}

MoeW Model::loadMoe(const std::string& prefix) {
    MoeW m;
    m.router = ws.loadRaw(prefix + "gate.weight");
    m.glu = ws.matrix(256 * 512 * 2, 2048, 4, 64);
    ws.addRows(m.glu, prefix + "switch_mlp.gate_proj.weight", 0, 2);
    ws.addRows(m.glu, prefix + "switch_mlp.up_proj.weight", 1, 2);
    m.down = ws.load(prefix + "switch_mlp.down_proj.weight", 512, 4, 64);
    m.sglu = ws.matrix(512 * 2, 2048, 8, 128);
    ws.addRows(m.sglu, prefix + "shared_expert.gate_proj.weight", 0, 2);
    ws.addRows(m.sglu, prefix + "shared_expert.up_proj.weight", 1, 2);
    m.sdown = ws.load(prefix + "shared_expert.down_proj.weight", 512, 8, 128);
    m.sgate = ws.load(prefix + "shared_expert_gate.weight", 2048, 8, 64);
    return m;
}

AttnW Model::loadAttn(const std::string& prefix) {
    AttnW a;
    a.proj = ws.matrix(9856, 2048, 8, 64);
    int r = ws.addRows(a.proj, prefix + "q_proj.weight");
    r = ws.addRows(a.proj, prefix + "k_proj.weight", r);
    r = ws.addRows(a.proj, prefix + "v_proj.weight", r);
    ws.addRows(a.proj, prefix + "indexer.index_qk_proj.weight", r);
    a.o = ws.load(prefix + "o_proj.weight", 4096, 8, 64);
    a.qn = ws.normScale(prefix + "q_norm.weight");
    a.kn = ws.normScale(prefix + "k_norm.weight");
    a.iqn = ws.normScale(prefix + "indexer.q_layernorm.weight");
    a.ikn = ws.normScale(prefix + "indexer.k_layernorm.weight");
    return a;
}

GdnW Model::loadGdn(const std::string& prefix) {
    GdnW g;
    g.proj = ws.matrix(12352, 2048, 8, 64);
    int r = ws.addRows(g.proj, prefix + "in_proj_qkv.weight");
    r = ws.addRows(g.proj, prefix + "in_proj_z.weight", r);
    r = ws.addRows(g.proj, prefix + "in_proj_a.weight", r);
    ws.addRows(g.proj, prefix + "in_proj_b.weight", r);
    g.o = ws.load(prefix + "out_proj.weight", 4096, 8, 64);
    g.convW = ws.upload(ws.readF32(prefix + "conv1d.weight"));
    g.normW = ws.upload(ws.readF32(prefix + "norm.weight"));
    auto a = ws.readF32(prefix + "A_log");
    for (auto& v : a) v = expf(v);
    g.aExp = ws.upload(a);
    g.dt = ws.upload(ws.readF32(prefix + "dt_bias"));
    return g;
}

PleW Model::loadPle(const std::string& prefix) {
    PleW pw;
    pw.on = true;
    const std::string ep = prefix + "ple_embedding.";
    pw.proj = ws.matrix(10240, 2048, 8, 64);
    int r = ws.addRows(pw.proj, prefix + "key_proj.weight");
    ws.addRows(pw.proj, prefix + "value_proj.weight", r);
    pw.nk = ws.normScale(prefix + "norm_key.weight");
    pw.nq = ws.normScale(prefix + "norm_query.weight");
    pw.nc = ws.normScale(prefix + "norm_conv.weight");
    pw.convW = ws.upload(ws.readF32(prefix + "conv1d.weight"));
    auto mult = ws.readI64(ep + "layer_multipliers");
    auto sz = ws.readI64(ep + "ngram_heads_vocab_sizes"), ofs = ws.readI64(ep + "ngram_heads_offsets");
    check(mult.size() == 3 && sz.size() == 16 && ofs.size() == 16, "ngram head tables");
    std::copy(mult.begin(), mult.end(), pw.mult);
    std::copy(sz.begin(), sz.end(), pw.sizes);
    std::copy(ofs.begin(), ofs.end(), pw.offs);
    pw.shardSize = ((ofs[15] + sz[15] + 511) / 512 * 512) / 128;
    for (int sh = 0; sh < 128; sh++) {
        std::string base = ep + "ngram_embedding.shards." + std::to_string(sh);
        const TensorRef& rw = ws.ref(base + ".weight");
        check(rw.shape[0] == pw.shardSize && rw.shape[1] == 16, "ngram shard shape");
        pw.w[sh] = ws.ptr(base + ".weight");
        pw.s[sh] = ws.ptr(base + ".scales");
        pw.b[sh] = ws.ptr(base + ".biases");
        pw.fd[sh] = ws.file(rw).fd;
        pw.base[sh] = (const uint8_t*)ws.file(rw).base;
    }
    return pw;
}

void Model::loadPipelines() {
    for (int T = 1; T <= kStep; T++) {
        std::string t = "_t" + std::to_string(T);
        auto p = [&](const char* n) { return Metal::get().pipe(n + t); };
        pt[T] = {p("proj"), p("one"), p("head"), p("hc_down"), p("oproj"), p("hc_up"), p("gdn_proj"), p("gdn_step"), p("router")};
    }
    auto p = [&](const char* n) { return Metal::get().pipe(n); };
    ps = {p("hc_norm"), p("attn_prep"), p("idx_keys"), p("idx_query"), p("idx_score"), p("idx_select"),
          p("attn_step"), p("attn_short"), p("attn_batch"), p("topk"), p("glu_expert"), p("glu_shared"), p("moe_down"), p("ple_gate"), p("ple_add")};
    pf = {p("pf_embed"), p("pf_rows"), p("pf_score"), p("pf_dot"), p("pf_hcact"), p("pf_hcmix"), p("pf_conv"), p("pf_ring"),
          p("pf_gdn"), p("pf_gnorm"), p("pf_glu"), p("pf_sort"), p("pf_xglu"), p("pf_xdown"), p("pf_moesum")};
    auto q = [&](const std::string& n) { return Tiled{Metal::get().pipe("qmm_" + n), Metal::get().pipe("qmm_" + n + "_rest")}; };
    qmm = {q("wide"), q("up"), q("proj"), q("oproj"), q("router"), q("sglu"), q("sdown")};
    pRms = p("rms_row");
    pMtpSum = p("mtp_sum");
    pCopy = p("copy4");
}
