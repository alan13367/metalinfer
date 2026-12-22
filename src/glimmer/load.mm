// Reads the checkpoint and prepares everything the passes need.
#include "glimmer/glimmer.h"
#include "base/json.h"
#include <algorithm>
#include <cmath>

using namespace glimmer;

void Glimmer::load(const std::string& dir, const ModelOptions& options) {
    maxSeq = options.maxContext / 8 * 8;   // whole tiles of keys
    const Json root = parseJson(readFile(dir + "/config.json")), &t = root["text_config"];
    nVocab = t["vocab_size"].asInt();
    auto is = [&](const char* key, double v) { return fabs(t[key].asNum() - v) <= 1e-6 * fabs(v); };
    check(is("hidden_size", kHidden) && is("intermediate_size", kInter) && is("num_attention_heads", kHeads) && is("num_key_value_heads", kKV) &&
              is("head_dim", kHeadDim) && is("sliding_window", kWindow) && is("rms_norm_eps", 1e-5) && is("post_norm_eps", 1e-8) &&
              is("qk_scale_factor", 3.87) && is("output_multiplier", 0.19611613513818404) && is("final_logit_softcapping", 20) && nVocab % 64 == 0,
          "the kernels are specialised for Muse Glimmer 30B");
    for (auto& v : t["layer_types"].arr) full.push_back(v.asStr() == "full_attention");
    check((int)full.size() == t["num_hidden_layers"].asInt(), "config.json: layer_types");
    layers.resize(full.size());
    ropeTheta = t["rope_parameters"]["rope_theta"].asNum();
    maxSeq = std::min(maxSeq, t["max_position_embeddings"].asInt());
    ws.open(dir);
    if (ws.has("vision_projection.weight")) vision.open(dir, root);
    speculate = options.speculate && options.draft.size();
    if (speculate) drafter.open(options.draft, nVocab, DFlash::kGlimmer);
    allocState();
    reset();
    loadPipelines();
    if (options.weights) wake();
}

void Glimmer::wake() {
    if (weightsIn) return;
    loadWeights();
    if (speculate) drafter.loadWeights();
    Metal::get().wire();
    weightsIn = true;
}

void Glimmer::sleep() {
    if (!weightsIn) return;
    weightsIn = false;
    if (lastPass.cb) lastPass.wait();
    lastPass = {};
    dropAhead();   // encoded with the buffers that go now
    for (Layer& L : layers) L = {};
    embed = {};
    lmHead = {};
    finalNorm = ropeFreq = {};
    drafter.release();
    ws.release();
}

void Glimmer::loadWeights() {
    const std::string P = "language_model.model.";
    embed = ws.packed(P + "embed_tokens.weight", kHidden);
    lmHead = ws.dense("language_model.lm_head.weight", kHidden);
    check(embed.M == nVocab && embed.G == 64 && lmHead.M == nVocab, "vocab mismatch");
    finalNorm = ws.upload(ws.readF32(P + "norm.weight"));   // used as it is, unlike those of the layers
    for (size_t i = 0; i < layers.size(); i++) {
        const std::string p = P + "layers." + std::to_string(i) + ".", a = p + "self_attn.", m = p + "mlp.";
        Layer& L = layers[i];
        L.q = ws.dense(a + "q_proj.weight", kHidden);
        L.k = ws.dense(a + "k_proj.weight", kHidden);
        L.v = ws.dense(a + "v_proj.weight", kHidden);
        L.gate = ws.dense(a + "gate_proj.weight", kHidden);
        L.o = ws.dense(a + "o_proj.weight", kQ);
        L.mlpGate = ws.dense(m + "gate_proj.weight", kHidden);
        L.up = ws.dense(m + "up_proj.weight", kHidden);
        L.down = ws.dense(m + "down_proj.weight", kInter);
        check(L.q.M == kQ && L.gate.M == kQ && L.k.M == kKV * kHeadDim && L.v.M == L.k.M && L.o.M == kHidden && L.mlpGate.M == kInter &&
                  L.up.M == kInter && L.down.M == kHidden, "unexpected shapes in layer " + std::to_string(i));
        L.preAttn = ws.normScale(p + "input_layernorm.weight");
        L.postAttn = ws.normScale(p + "post_attention_layernorm.weight");
        L.preMlp = ws.normScale(p + "pre_feedforward_layernorm.weight");
        L.postMlp = ws.normScale(p + "post_feedforward_layernorm.weight");
    }
    std::vector<float> f(kHeadDim / 2);
    for (size_t i = 0; i < f.size(); i++) f[i] = (float)pow(ropeTheta, -(double)i / f.size());
    ropeFreq = ws.upload(f);
    ws.run();
}

void Glimmer::loadPipelines() {
    auto p = [](const char* n) { return Metal::get().pipe(n); };
    ps = {p("gl_embed"), p("norm_6656"), p("act_19968"), p("gl_prep"), p("gl_attn_step"), p("gl_attn_many"), p("gl_limit"), p("gl_image")};
    ops.load();
    if (speculate) drafter.loadPipelines();
}
