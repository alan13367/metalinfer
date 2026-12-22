// Reads the checkpoint and prepares everything the passes need.
#include "qwen4/qwen4.h"
#include "qwen4/internal.h"
#include <algorithm>
#include <cmath>

void Qwen4::load(const std::string& dir, const ModelOptions& options) {
    maxSeq = options.maxContext / 4 * 4;   // whole key blocks
    cfg = Qwen4Config::load(dir);
    nVocab = cfg.vocab;
    check(cfg.hidden == 2048 && cfg.hcCount == 4 && cfg.hcLowrank == 256 && cfg.nHeads == 16 && cfg.nKVHeads == 2 &&
              cfg.headDim == 256 && cfg.linKHeads == 16 && cfg.linVHeads == 32 && cfg.linKDim == 128 && cfg.linVDim == 128 &&
              cfg.nExperts == 256 && cfg.topK == 8 && cfg.moeInter == 512 && cfg.sharedInter == 512 && cfg.convKernel == 4 &&
              cfg.ngramSize == 3 && cfg.headsPerNgram == 8 && cfg.pleEmbedDim == 2048 && cfg.pleConvKernel == 4 && cfg.rotaryDim == 64,
          "the kernels are specialised for Qwen4-35B-A3B");
    ws.open(dir);
    flash = options.speculate && options.draft.size();
    if (flash) drafter.open(options.draft, nVocab, DFlash::kQwen4);
    const bool hasMtp = !flash && ws.has("mtp.fc_hidden.weight");
    if (ws.has("vision_tower.patch_embed.proj.weight")) vision.open(dir);
    layers.resize(cfg.nLayers + hasMtp);
    for (int i = 0; i < (int)layers.size(); i++) layers[i].full = i == cfg.nLayers || cfg.layerTypes[i] == 1;
    speculate = options.speculate && hasMtp;
    allocState();
    reset();
    loadPipelines();
    // Its copies of the weights would not fit next to a long context in less.
    useAne = options.ane && [NSProcessInfo processInfo].physicalMemory >= 36ull << 30;
    if (options.weights) wake();
}

void Qwen4::wake() {
    if (weightsIn) return;
    loadWeights();
    if (flash) drafter.loadWeights();
    Metal::get().wire();
    weightsIn = true;
    if (useAne) offload.start(layers, cfg.nLayers, kChunk);
}

void Qwen4::sleep() {
    if (!weightsIn) return;
    weightsIn = false;
    if (lastPass.cb) lastPass.wait();
    lastPass = {};
    dropAhead();   // encoded with the buffers that go now
    offload.stop();
    for (LayerW& L : layers) {
        const bool full = L.full;
        L = {};
        L.full = full;
    }
    embed = lmHead = {};
    mixer = {};
    mtp = {};
    ropeFreq = {};
    drafter.release();
    ws.release();
}

void Qwen4::loadWeights() {
    const std::string P = "language_model.model.";
    embed = ws.load(P + "embed_tokens.weight", 2048, 8, 64);
    lmHead = ws.load("language_model.lm_head.weight", 2048, 6, 64);
    check(embed.M == cfg.vocab && lmHead.M == cfg.vocab, "vocab mismatch");
    mixer = loadHc(P + "hyper_connection_mixer.");
    for (int i = 0; i < cfg.nLayers; i++) {
        const std::string prefix = P + "layers." + std::to_string(i) + ".";
        LayerW& L = layers[i];
        L.ahc = loadHc(prefix + "attn_hyper_connection.");
        L.mhc = loadHc(prefix + "mlp_hyper_connection.");
        L.moe = loadMoe(prefix + "mlp.");
        if (L.full) L.attn = loadAttn(prefix + "self_attn.");
        else L.gdn = loadGdn(prefix + "linear_attn.");
        if (std::count(cfg.pleLayers.begin(), cfg.pleLayers.end(), i)) L.ple = loadPle(prefix + "ple.");
    }
    if ((int)layers.size() > cfg.nLayers) {
        mtp.mixer = loadHc("mtp.hyper_connection_mixer.");
        mtp.fcE = ws.load("mtp.fc_embedding.weight", 2048, 8, 64);
        mtp.fcH = ws.load("mtp.fc_hidden.weight", 2048, 8, 64);
        mtp.normE = ws.normScale("mtp.pre_fc_norm_embedding.weight");
        mtp.normH = ws.normScale("mtp.pre_fc_norm_hidden.weight");
        LayerW& L = layers[cfg.nLayers];
        L.ahc = loadHc("mtp.layers.0.attn_hyper_connection.");
        L.mhc = loadHc("mtp.layers.0.mlp_hyper_connection.");
        L.attn = loadAttn("mtp.layers.0.self_attn.");
        L.moe = loadMoe("mtp.layers.0.mlp.");
    }
    std::vector<float> f(32);
    for (int i = 0; i < 32; i++) f[i] = powf(cfg.ropeTheta, -(float)i / 32.0f);
    ropeFreq = ws.upload(f);
    ws.run();
}

HcW Qwen4::loadHc(const std::string& prefix) {
    HcW h;
    h.down = ws.matrix(288, 8192, 8, 64);   // 256 mix rows, 4 inject rows (none in the final mixer), padding
    int r = ws.addRows(h.down, prefix + "input_mix_weight_down.weight");
    if (ws.has(prefix + "block_inject_weight.weight")) ws.addRows(h.down, prefix + "block_inject_weight.weight", r);
    h.up = ws.matrix(8192, 256, 8, 64);     // row (stream s, j) -> j*4 + s
    for (int s = 0; s < 4; s++) ws.addRows(h.up, prefix + "input_mix_weight_up.weight", s, 4, s * 2048, 2048);
    h.norm = ws.normScale(prefix + "hc_norm.weight");
    return h;
}

MoeW Qwen4::loadMoe(const std::string& prefix) {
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

AttnW Qwen4::loadAttn(const std::string& prefix) {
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

GdnW Qwen4::loadGdn(const std::string& prefix) {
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

PleW Qwen4::loadPle(const std::string& prefix) {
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

void Qwen4::loadPipelines() {
    auto p = [](const std::string& n) { return Metal::get().pipe(n); };
    auto family = [&](const std::string& t) {
        return Pipes{p("proj" + t), p("head" + t), p("hc_down" + t), p("oproj" + t), p("hc_up" + t), p("gdn_proj" + t), p("router" + t),
                     p("topk" + t), p("glu_expert" + t), p("glu_shared" + t), p("moe_down" + t)};
    };
    one = family("_one");
    multi = family("_multi");
    ps = {p("hc_norm"), p("attn_prep"), p("idx_keys"), p("idx_raw"), p("idx_query"), p("idx_score"), p("idx_select"),
          p("attn_step"), p("attn_short"), p("attn_batch"), p("gdn_step"), p("gdn_conv"), p("ple_gate"), p("ple_add")};
    pf = {p("pf_embed"), p("pf_image"), p("pf_rows"), p("pf_score"), p("pf_dot"), p("pf_hcact"), p("pf_hcmix"), p("pf_conv"), p("pf_ring"),
          p("pf_gdn"), p("pf_gnorm"), p("pf_glu"), p("pf_sort"), p("pf_xglu"), p("pf_xdown"), p("pf_moesum")};
    // The limits are where the times of the kernels cross.
    sharedUp = p("hc_up_shared");
    qmm = {.wide = Tiled("wide").upTo(256, 16, 16, 16).upTo(1024, 16, 32, 16).remainder(16, 16),
           .up = Tiled("up").upTo(32, 16, 16, 1).remainder(16, 1),
           .proj = Tiled("proj").upTo(128, 32, 16, 4).remainder(32, 4), .oproj = Tiled("oproj").upTo(128, 16, 16, 8).remainder(16, 8),
           .router = Tiled("router").upTo(512, 8, 16, 8), .sglu = Tiled("sglu").upTo(256, 16, 16, 8),
           .sdown = Tiled("sdown").upTo(128, 16, 16, 4), .head = Tiled("head", false).upTo(std::max(kShared, DFlash::kQwen4.places), 32, 16, 4).remainder(32, 4),
           .hcDown = Tiled("hcdown", false).upTo(kShared, 16, 16, 16).remainder(16, 16)};
    sharedDown = p("shared_down_multi");
    pRms = p("rms_row");
    pMtpSum = p("mtp_sum");
    pHidden = p("hidden_push");
    pArgPart = p("argmax_part");
    pArgPick = p("argmax_pick");
    pAnePut = p("ane_put");
    pAneGet = p("ane_get");
    pAnePutGates = p("ane_put_gates");
    pAneGetGates = p("ane_get_gates");
    pAneNorm = p("ane_norm");
    pAneStream = p("ane_put_stream");
    pAneAdd = p("ane_add");
    if (!flash) return;
    drafter.loadPipelines();
    drafting.embed = [this](Cmd& c, MBuf ids, MBuf x, int T) {
        c.bind(pf.embed, {embed.w, embed.sb, ids, x}, {1});
        c.threads(pf.embed, 512, T, 256);
    };
    // Only the first and the last rows of the matrix, as the drafts are chosen from those.
    drafting.head = [this, plain = p("df_plain")](Cmd& c, MBuf in, MBuf, MBuf logits, int T) {
        constexpr int common = DFlash::kQwen4.common, special = DFlash::kSpecial;
        c.bind(plain, {in, s.mxd}, {});
        c.threads(plain, 512 * T, 1, 256);
        c.barrier();
        const size_t end = cfg.vocab - special;
        const MBuf w = lmHead.w.at(end * 2048 * 6 / 8), sb = lmHead.sb.at(end * 32 * F), rest = logits.at(common * F);
        if (T > kStep) {
            encodeTiled(c, qmm.head, lmHead.w, lmHead.sb, s.mxd, logits, common, 2048, common + special, T);
            encodeTiled(c, qmm.head, w, sb, s.mxd, rest, special, 2048, common + special, T);
            return;
        }
        c.run(multi.head, {lmHead.w, lmHead.sb, s.mxd, logits, s.mxd, s.mxd}, {common, common + special, T, 0}, common / 32, 4);
        c.run(multi.head, {w, sb, s.mxd, rest, s.mxd, s.mxd}, {special, common + special, T, 0}, special / 32, 4);
    };
}
